"""
train_unet.py — lightning U-Net on AGG_HOURS-hour windows (default 12 h).

Three loss options (same data, model and split, so they compare cleanly as an ablation):

  LOSS = 'poisson'  (recommended)  model predicts log(expected strokes); Poisson loss on raw counts.
                    The prediction is the MEAN number of strokes, so monthly means match observations.
  LOSS = 'mse'                     Jones et al.: MSE on z-scored stroke counts. MSE_UNNORM chooses how
                    predictions are turned back into strokes ('direct' or Jones's 'jones' re-standardisation).
  LOSS = 'log_mse'                 MSE on z-scored log1p(strokes). Predicts a "typical" value, which is
                    far below the mean for rare, bursty lightning → intensity is underestimated.

AGG_HOURS  any whole number of hours (e.g. 3, 6, 12, 24, 48). Each window length gets its own cached
           data file, checkpoint and predictions file, so runs never overwrite each other.

CALIBRATE = True  additionally applies quantile mapping fitted on the VALIDATION year, so the
                  distribution of predicted intensities matches the observed one (test is never used).

--hourly          the model sees every hour of the window (AGG_HOURS × inputs channels) instead of the window
                  mean; the target is still the lightning sum of the window (python train_unet.py --inputs
                  ours+burq+ir --hourly). The hourly inputs are built once into a float16 file in the data folder.

TARGET = 'ildn'   (--target ildn) learns the Israeli network (ILDN) instead of WWLLN: the model still sees
                  the whole domain, but the loss and the scores use only the cells of ILDN_BOX. Needs
                  process_ildn.py first. --finetune starts from the WWLLN model (transfer learning).
"""
import xarray as xr
import numpy as np
import os
import sys
import json
import hashlib
import datetime
import random
import math
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.stats import pearsonr
from sklearn.metrics import r2_score

import torch
import torch.nn as nn
import torch.optim as optim

# ── Config ─────────────────────────────────────────────────────────────────────
LOSS      = 'poisson'          # 'poisson' | 'mse' (Jones et al.) | 'log_mse'
MSE_UNNORM = 'direct'          # LOSS='mse' only: 'direct' = invert the z-score with the training mean/std
                               # 'jones'  = Jones et al.: re-standardise the predictions with their own
                               #            mean/std first, then give them the training mean/std.
                               # Only post-processing changes: set RETRAIN = False to reuse the MSE model.
AGG_HOURS = 12                 # window length in hours: any whole number (3, 6, 12, 24, 48 …)
CALIBRATE = True               # quantile-map predictions to the observed distribution (fit on val year)
RETRAIN   = False               # False = reuse the saved checkpoint (e.g. after fixing test-year data only).
                               # Refused if the checkpoint was trained on different years/inputs (no leakage).

# Extra experiments for the thesis figures. Leave these at their defaults in the file and switch them on
# from the command line instead, e.g.  python train_unet.py --lags 3 --seed 14
# Each variant writes its own checkpoint and predictions file (name ends in RUN_TAG), so the main run is
# never overwritten and thesis_figures.py / audit.py / ildn_eval.py keep reading the main run.
N_LAGS        = 1              # 1 = inputs of the current window only; 3 = also the two previous windows
                               #     (storm history, Fig. 13). Inputs are stacked oldest → newest.
LAG_CONTROL   = False          # N_LAGS > 1 only: the earlier slots get inputs of RANDOM other windows (same
                               #     split) — same number of inputs, no storm history (control run, Fig. 13)
LEAD          = 0              # 0 = the inputs end with the window whose lightning is predicted; K > 0: the model
                               #     sees ONLY the inputs of K windows earlier (K × AGG_HOURS h) — a forecast,
                               #     nothing from the predicted window itself (Fig. 13, --lead 1 / 2 / 3)
HOURLY        = False          # True (--hourly): the model sees every hour of the window instead of the window mean:
                               #     AGG_HOURS hourly steps × the inputs (12 × 15 = 180 channels, oldest hour first);
                               #     the target is still the lightning sum of the window. The standardised hourly inputs
                               #     are kept in a float16 file in the data folder (hourly_inputs_…_f16.npy, about 19 GB
                               #     for 15 inputs) and batches are read from it, so memory is not a problem.
N_TRAIN_YEARS = None           # None = all training years; N = only the last N training years (learning curve)

SEED       = 13                # random seed (other seeds: --seed 14 …)

INPUTS     = 'ours'            # which inputs the model sees (--inputs):
                               #   'ours'      = the 8 inputs used so far (IMERG rain, CAPE, K index, Total Totals,
                               #                 cloud ice at 500 hPa, total column cloud ice and liquid, land-sea mask)
                               #   'burq'      = the 5 of Burq et al. (2026): ERA5 convective precipitation, most-unstable
                               #                 lifted index, most-unstable mixing ratio, mean RH 850–500 hPa, land-sea mask
                               #                 (download_burq_vars.py, then build_jones_netcdf.py)
                               #   'ours+burq' = our 8 plus Burq's 4 new ones (12 inputs)
                               #   'ours+burq+ir' = those 12 plus 3 from the satellite infrared (GPM_MERGIR,
                               #                 download_mergir.py): mean and coldest cloud-top temperature,
                               #                 share of cloud tops colder than 235 K (15 inputs)
                               #   'ours+burq+ir+aer' = those 15 plus 4 aerosol optical depths from MERRA-2
                               #                 (download_merra2_aer.py): total, dust, sea salt, sulfate (19 inputs)

NORM       = 'all'             # how inputs are standardised (z-score):
                               #   'all'   = one mean and std per input, over all months of the training years:
                               #             the model sees actual levels (July CAPE high, January CAPE low)
                               #   'month' = a separate mean and std for each calendar month (the earlier runs):
                               #             the model sees only how unusual a value is for its month

ACTIVE_MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]   # months used for TRAINING and VALIDATION.
                               # [10, 11, 12] = the Oct–Dec runs (files named _OND_, as before);
                               # the whole year writes files named _ALL_. Other months: --months 6 7 8
TEST_MONTHS   = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]   # months of the test years (and EXTRA_PRED_YEARS)
                               # that are predicted and scored: the whole year, also for a model trained on
                               # Oct–Dec only, so every model is judged on complete test years.

TARGET     = 'wwlln'           # which lightning the model learns (--target):
                               #   'wwlln' = WWLLN over the whole domain (all runs so far)
                               #   'ildn'  = the Israeli network ILDN, only in ILDN_BOX (python process_ildn.py first).
                               #             The model still sees the whole domain; the loss uses the box cells only.
FINETUNE   = False             # --target ildn only (--finetune): start from the WWLLN model with the same inputs and
                               #   seed (transfer learning) instead of random weights; learning rate FT_LR
FT_LAST    = 0                 # with FINETUNE (--finetune-last N): train only the last N blocks of the U-Net and freeze
                               #   the rest — 1 = the output layer only (33 numbers), 2 = + the last decoder block,
                               #   3 = + the decoder block before it … ; 0 = train everything. Learning rate FT_LAST_LR

DATA_DIR   = '/home/ec2-user/ML_Thesis_with_DL/data'
DATA_PATH  = f'{DATA_DIR}/jones_israel_all_years.nc'            # hourly source file

# ── command-line overrides (python train_unet.py --help) ──
import argparse
_ap = argparse.ArgumentParser(description='Train the lightning U-Net. Without options: the settings in this file.')
_ap.add_argument('--lags', type=int, help='N_LAGS: number of windows the model sees (3 = storm history, Fig. 13)')
_ap.add_argument('--lag-control', action='store_true', help='LAG_CONTROL: earlier slots from random other windows')
_ap.add_argument('--lead', type=int, help='LEAD: use only the inputs of this many windows earlier (a forecast)')
_ap.add_argument('--hourly', action='store_true',
                 help='HOURLY: every hour of the window as input (AGG_HOURS × inputs channels); target: the window sum')
_ap.add_argument('--train-years', type=int, help='N_TRAIN_YEARS: train on the last N training years only (learning curve)')
_ap.add_argument('--seed', type=int, help='SEED: random seed')
_ap.add_argument('--norm', choices=['all', 'month'], help="NORM: 'all' (one mean/std) or 'month' (per calendar month)")
_ap.add_argument('--months', type=int, nargs='+', help='ACTIVE_MONTHS, e.g. --months 10 11 12 (the Oct–Dec run)')
_ap.add_argument('--retrain', action='store_true', help='RETRAIN = True')
_ap.add_argument('--inputs', choices=['ours', 'burq', 'ours+burq', 'ours+burq+ir', 'ours+burq+ir+aer'],
                 help="INPUTS: 'ours' (the 8 so far), 'burq' (Burq et al. 2026), 'ours+burq' (12), "
                      "'ours+burq+ir' (12 + cloud-top temperature, 15), 'ours+burq+ir+aer' (15 + aerosols, 19)")
_ap.add_argument('--target', choices=['wwlln', 'ildn'],
                 help="TARGET: 'wwlln' (default) or 'ildn' (the Israeli network; run process_ildn.py first)")
_ap.add_argument('--finetune-last', type=int, metavar='N',
                 help='FT_LAST: fine-tune only the last N blocks (1 = output layer, 2 = + last decoder block); '
                      'implies --finetune')
_ap.add_argument('--finetune', action='store_true',
                 help='FINETUNE: with --target ildn, start from the WWLLN model of the same inputs and seed')
_ap.add_argument('--show-test', action='store_true', help='also print the test-year scores (only for the final model)')
_ap.add_argument('--ildn-split', type=int, nargs=2, metavar=('VAL', 'TEST'),
                 help='with --target ildn: one validation year and one test year, e.g. --ildn-split 2019 2023 '
                      '(training: every other year with ILDN data); default ILDN_VAL_YEARS / ILDN_TEST_YEARS')
_ap.add_argument('--config', metavar='FILE',
                 help='a JSON file {setting name: value} (from the Thesis GUI); its values replace those in this file')
_args, _ = _ap.parse_known_args()
if _args.lags:
    N_LAGS = _args.lags
if _args.lag_control:
    LAG_CONTROL = True
if _args.lead is not None:
    LEAD = _args.lead
if _args.hourly:
    HOURLY = True
if _args.train_years:
    N_TRAIN_YEARS = _args.train_years
if _args.seed is not None:
    SEED = _args.seed
if _args.norm:
    NORM = _args.norm
if _args.retrain:
    RETRAIN = True
if _args.inputs:
    INPUTS = _args.inputs
if _args.target:
    TARGET = _args.target
if _args.finetune:
    FINETUNE = True
if _args.finetune_last is not None:
    FT_LAST, FINETUNE = _args.finetune_last, True
SHOW_TEST = bool(_args.show_test)
if _args.months:
    ACTIVE_MONTHS = sorted(set(_args.months))

# --config FILE (a run from the Thesis GUI): each setting in the file replaces the value written in this script.
# The settings are applied right after the place where this script defines them (_from_config below).
_CONFIG = json.load(open(_args.config)) if _args.config else {}


def _from_config(*names):
    for n in names:
        if n in _CONFIG:
            globals()[n] = _CONFIG[n]


_from_config('LOSS', 'MSE_UNNORM', 'CALIBRATE', 'SEED', 'NORM', 'ACTIVE_MONTHS', 'TEST_MONTHS')
if _CONFIG:
    RETRAIN = True                  # a GUI run always trains its own model (its files end in _gui_<run name>)

# season in the file names: 'OND' (Oct–Dec, the original runs), 'ALL' (whole year), else e.g. 'M060708'
SEASON     = ('OND' if ACTIVE_MONTHS == [10, 11, 12] else 'ALL' if ACTIVE_MONTHS == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
              else 'M' + ''.join([f'{m:02d}' for m in ACTIVE_MONTHS]))
SEASON_TAG = '' if SEASON == 'OND' else f'_{SEASON}'          # in checkpoint names (Oct–Dec names unchanged)
CACHE_SEASON = 'ALL' if TEST_MONTHS == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] else SEASON   # training + test months
INPUT_TAG  = {'ours': '', 'burq': '_inburq', 'ours+burq': '_inoursburq',
              'ours+burq+ir': '_inoursburqir', 'ours+burq+ir+aer': '_inoursburqiraer'}[INPUTS]                            # '' keeps the old file names
_from_config('INPUT_TAG')
PREP_PATH  = f'{DATA_DIR}/jones_israel_{AGG_HOURS}h_{CACHE_SEASON}{INPUT_TAG}.nc'  # cached aggregated file (one per window length and input set)

# '' for the main run; e.g. '_lags3', '_lags3ctrl', '_train4y', '_seed14', '_lags3_seed14', '_inburq',
# '_inoursburqir_ildnft' (ILDN target, fine-tuned)
TARGET_TAG = '' if TARGET == 'wwlln' else (('_ildnft' + (f'last{FT_LAST}' if FT_LAST else '')) if FINETUNE else '_ildn')
if TARGET == 'ildn' and _args.ildn_split:          # e.g. '_ildn_v2019t2023': validation 2019, test 2023
    TARGET_TAG += f'_v{_args.ildn_split[0]}t{_args.ildn_split[1]}'
_OTHER_TAG = (('_hourly' if HOURLY else '') + (f'_lags{N_LAGS}' if N_LAGS > 1 else '') + ('ctrl' if N_LAGS > 1 and LAG_CONTROL else '')
              + (f'_lead{LEAD}' if LEAD else '')
              + (f'_train{N_TRAIN_YEARS}y' if N_TRAIN_YEARS else '') + (f'_seed{SEED}' if SEED != 13 else '')
              + (f'_norm{NORM}' if NORM != 'all' else ''))
if _CONFIG:
    _OTHER_TAG += f"_gui_{_CONFIG['RUN']}"
RUN_TAG    = INPUT_TAG + TARGET_TAG + _OTHER_TAG
RUN_NAME   = f'{AGG_HOURS}h_{LOSS}' + ('_jonesnorm' if LOSS == 'mse' and MSE_UNNORM == 'jones' else '') + RUN_TAG
CKPT_PATH  = f'{DATA_DIR}/unet_{AGG_HOURS}h_{LOSS}{SEASON_TAG}{RUN_TAG}_best.pt'   # same model for both MSE un-normalisations
OUT_PATH   = f'{DATA_DIR}/unet_{RUN_NAME}_{SEASON}_predictions.nc'
EXTRA_PATH = f'{DATA_DIR}/unet_{RUN_NAME}_{SEASON}_predictions_extra.nc'  # predictions for EXTRA_PRED_YEARS
VAL_PRED_PATH = f'{DATA_DIR}/unet_{RUN_NAME}_{SEASON}_predictions_val.nc'  # the validation years (graphs while developing)
BASE_CKPT_PATH = f'{DATA_DIR}/unet_{AGG_HOURS}h_{LOSS}{SEASON_TAG}{INPUT_TAG}{_OTHER_TAG}_best.pt'  # the WWLLN model
                                                                       # with the same settings (--finetune, comparison)

LAT_MIN, LAT_MAX = 30.0, 43.0
LON_MIN, LON_MAX = 10.0, 39.0

# Years left out completely (not used for training, validation or testing):
#   2025 — precipitation is all zeros in the source file (IMERG data gap). After re-downloading
#          IMERG 2025 and rebuilding the data files, remove 2025 from this list.
#   2023 — unusual year (few storms, mostly over land)
EXCLUDE_YEARS = [2023, 2025]
VAL_YEARS     = [2021, 2022]   # all choices (settings, experiments, early stopping, calibration) are made on these
TEST_YEARS    = [2024]         # the final exam: its scores are not printed (--show-test, once, at the very end)
# everything else (2013–2020) is training

# Excluded years that should still get predictions (the model never trains or validates on them), e.g.
# 2023 for the comparison with the Israeli network (ildn_eval.py). Years without complete inputs
# (like 2025, no IMERG for Oct–Dec) are skipped automatically. [] = none.
EXTRA_PRED_YEARS = [2023]

# --target ildn: ILDN (data/ildn_on_era5_grid_{year}.nc, from process_ildn.py) covers 2017-07 → 2020-06 and
# 2022-11 → 2024-06 (also 2009–2010, which have no input data). Training: the years with ILDN that are not
# validation/test (2017–2020); validation: ILDN_VAL_YEARS; test: TEST_YEARS (2024, Jan–Jun), as for WWLLN.
# Inputs are standardised with the WWLLN model's training years (2013–2020), so a fine-tuned model sees its
# inputs exactly as it did when it learned WWLLN.
# --ildn-split VAL TEST changes them, e.g. --ildn-split 2019 2023: validation 2019, test 2023 (a full year that the
# WWLLN models never saw: it is in EXCLUDE_YEARS), training the rest (Jul–Dec 2017, 2018, Jan–Jun 2020,
# Nov–Dec 2022, Jan–Jun 2024); the run names get '_v2019t2023'.
ILDN_VAL_YEARS = [2022, 2023]
ILDN_TEST_YEARS = [2024]
ILDN_BOX       = (30.0, 34.5, 32.0, 36.5)      # lat_min, lat_max, lon_min, lon_max — as in ildn_eval.py
ILDN_FMT       = f'{DATA_DIR}/ildn_on_era5_grid_{{year}}.nc'
FT_LR          = 1e-4                          # learning rate for --finetune (10× smaller: adjust, don't relearn)
FT_LAST_LR     = 1e-3                          # learning rate for --finetune-last: only a few numbers move, and the
                                               # frozen layers can't be damaged, so the usual rate
UNET_BLOCKS    = ['encoder0', 'encoder1', 'center', 'decoder1', 'decoder0', 'outputs']   # input → output
_from_config('EXCLUDE_YEARS', 'VAL_YEARS', 'TEST_YEARS', 'EXTRA_PRED_YEARS')
WWLLN_NOT_TRAIN = VAL_YEARS + TEST_YEARS + EXCLUDE_YEARS   # years the WWLLN models do not train on
if TARGET == 'ildn':
    if _args.ildn_split:
        ILDN_VAL_YEARS, ILDN_TEST_YEARS = [_args.ildn_split[0]], [_args.ildn_split[1]]
    VAL_YEARS, TEST_YEARS, EXCLUDE_YEARS, EXTRA_PRED_YEARS = ILDN_VAL_YEARS, ILDN_TEST_YEARS, [2025], []

OUR_INPUTS   = ['precipitation', 'total_totals_index', 'ciwc500',
                'total_column_cloud_ice_water', 'cape', 'k_index',
                'total_column_cloud_liquid_water', 'lsm']
BURQ_INPUTS  = ['cp', 'mu_li', 'mu_mixr', 'rh_500_850', 'lsm']
IR_INPUTS    = ['tb_mean', 'tb_min', 'cold_frac']
AER_INPUTS   = ['aod_total', 'aod_dust', 'aod_seasalt', 'aod_sulfate']   # MERRA-2 (download_merra2_aer.py)
feature_name = (OUR_INPUTS if INPUTS == 'ours' else BURQ_INPUTS if INPUTS == 'burq'
                else OUR_INPUTS + ['cp', 'mu_li', 'mu_mixr', 'rh_500_850'] if INPUTS == 'ours+burq'
                else OUR_INPUTS + ['cp', 'mu_li', 'mu_mixr', 'rh_500_850'] + IR_INPUTS if INPUTS == 'ours+burq+ir'
                else OUR_INPUTS + ['cp', 'mu_li', 'mu_mixr', 'rh_500_850'] + IR_INPUTS + AER_INPUTS)
output_name  = ['ltg']
_from_config('feature_name')

# skewed inputs (mostly near 0, a few very large values) get log(1 + x); only those among the inputs are used
LOG_FEATURES = ['cape', 'precipitation', 'total_column_cloud_ice_water',
                'ciwc500', 'total_column_cloud_liquid_water', 'cp'] + AER_INPUTS   # aerosol optical depths: skewed too
LOG_USED     = [v for v in LOG_FEATURES if v in feature_name]
LOG_TARGET   = (LOSS == 'log_mse')     # 'poisson' and 'mse' work on raw counts
WCD_MIN      = -2000.0

BATCH_SIZE = 16                        # short windows (1–6 h) give many more samples: 32–64 trains faster
EPOCHS     = 100
PATIENCE   = 10
LR         = 1e-3
GRAD_CLIP  = 1.0                       # protects against the occasional huge storm count
_from_config('BATCH_SIZE', 'EPOCHS', 'PATIENCE', 'LR', 'GRAD_CLIP')

FSS_THRESHOLD = 1.0                    # strokes per window
FSS_WINDOW    = 3

if LOSS not in ('poisson', 'mse', 'log_mse'):
    sys.exit(f"LOSS must be 'poisson', 'mse' or 'log_mse' (got {LOSS!r})")
if TARGET not in ('wwlln', 'ildn'):
    sys.exit(f"TARGET must be 'wwlln' or 'ildn' (got {TARGET!r})")
if TARGET == 'ildn' and LOSS != 'poisson':
    sys.exit("--target ildn needs LOSS = 'poisson' (its loss skips the cells without ILDN data)")
if not (isinstance(FT_LAST, int) and 0 <= FT_LAST <= len(UNET_BLOCKS)):
    sys.exit(f"FT_LAST must be 0–{len(UNET_BLOCKS)} (got {FT_LAST!r})")
if FINETUNE and TARGET != 'ildn':
    sys.exit("--finetune is for --target ildn (start the ILDN model from the WWLLN model)")
if not (ACTIVE_MONTHS and set(ACTIVE_MONTHS) <= set(range(1, 13))):
    sys.exit(f"ACTIVE_MONTHS must be months 1–12 (got {ACTIVE_MONTHS})")
if TEST_MONTHS not in (list(ACTIVE_MONTHS), list(range(1, 13))):
    sys.exit(f"TEST_MONTHS must be the whole year or the same as ACTIVE_MONTHS (got {TEST_MONTHS})")
CACHE_MONTHS = list(range(1, 13)) if CACHE_SEASON == 'ALL' else list(ACTIVE_MONTHS)   # months in the aggregated file
if not set(EXTRA_PRED_YEARS) <= set(EXCLUDE_YEARS):
    sys.exit(f"EXTRA_PRED_YEARS must be excluded years (never used for training or validation); "
             f"{sorted(set(EXTRA_PRED_YEARS) - set(EXCLUDE_YEARS))} are not in EXCLUDE_YEARS")
if not (isinstance(N_LAGS, int) and N_LAGS >= 1):
    sys.exit(f"N_LAGS must be a whole number ≥ 1 (got {N_LAGS!r})")
if HOURLY and (N_LAGS > 1 or LEAD or TARGET != 'wwlln'):
    sys.exit("--hourly works with the WWLLN target and without --lags / --lead")
if LAG_CONTROL and N_LAGS == 1:
    sys.exit("LAG_CONTROL needs N_LAGS > 1 (e.g. --lags 3 --lag-control)")
if not (isinstance(LEAD, int) and LEAD >= 0):
    sys.exit(f"LEAD must be a whole number ≥ 0 (got {LEAD!r})")
if NORM not in ('all', 'month'):
    sys.exit(f"NORM must be 'all' or 'month' (got {NORM!r})")
if MSE_UNNORM not in ('direct', 'jones'):
    sys.exit(f"MSE_UNNORM must be 'direct' or 'jones' (got {MSE_UNNORM!r})")
if not (isinstance(AGG_HOURS, int) and AGG_HOURS >= 1):
    sys.exit(f"AGG_HOURS must be a whole number of hours ≥ 1 (got {AGG_HOURS!r})")
if 24 % AGG_HOURS and AGG_HOURS % 24:
    print(f"NOTE: {AGG_HOURS} h does not divide a day evenly, so windows start at different times of day "
          f"(the diurnal cycle is mixed across windows).", flush=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE} | LOSS={LOSS}" + (f" ({MSE_UNNORM} un-normalisation)" if LOSS == 'mse' else '')
      + f" | window {AGG_HOURS} h | CALIBRATE={CALIBRATE}"
      + (f" | run tag '{RUN_TAG}'" if RUN_TAG else '') + f" | seed {SEED}"
      + f" | inputs standardised {'over all months' if NORM == 'all' else 'per month'}"
      + (f" | hourly inputs ({AGG_HOURS} steps)" if HOURLY else '')
      + (f" | target ILDN, box {ILDN_BOX}" + (', fine-tuned from the WWLLN model' if FINETUNE else ', from scratch')
         if TARGET == 'ildn' else ''), flush=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


# ── 1. Aggregated dataset (cached; rebuilt automatically when settings or source data change) ──
CACHE_KEY = {
    'agg_hours': AGG_HOURS,
    'months':    CACHE_MONTHS,
    'domain':    [LAT_MIN, LAT_MAX, LON_MIN, LON_MAX],
    'variables': feature_name + output_name,
    'wcd_min':   WCD_MIN,
}

def source_stamp():
    """Modification time of the hourly source file (None if it isn't on this machine)."""
    return f"{os.path.getmtime(DATA_PATH):.0f}" if os.path.exists(DATA_PATH) else None

def cache_status():
    """(is_valid, reason). The cache is only reused if it was built with the same settings
    from the same version of the hourly file."""
    if not os.path.exists(PREP_PATH):
        return False, 'no cached file yet'
    with xr.open_dataset(PREP_PATH) as c:
        attrs = dict(c.attrs)
    for k, v in CACHE_KEY.items():
        if attrs.get(k) != str(v):
            return False, f"setting '{k}' differs (cache: {attrs.get(k)}, now: {v})"
    stamp = source_stamp()
    if stamp is not None and attrs.get('source_mtime') != stamp:
        return False, f'{os.path.basename(DATA_PATH)} changed since the cache was built'
    return True, 'settings and source file unchanged'

def build_aggregated():
    print(f"Building {AGG_HOURS}-hourly dataset from hourly file...", flush=True)
    ds = xr.open_dataset(DATA_PATH)
    lat_mask = (ds.lat >= LAT_MIN) & (ds.lat <= LAT_MAX)
    lon_mask = (ds.lon >= LON_MIN) & (ds.lon <= LON_MAX)
    # the windows kept are decided on all candidate inputs that are in the file (ours, Burq's, cloud-top), not
    # only on this run's, so every input set (--inputs) uses exactly the same windows and their scores are
    # comparable. A candidate that is missing for a whole year (e.g. not downloaded) is left out of the check
    # for that year, so it cannot remove a year from the other input sets.
    check_extra = [v for v in OUR_INPUTS + BURQ_INPUTS + IR_INPUTS if v in ds and v not in feature_name]
    ds = ds.isel(lat=lat_mask.values, lon=lon_mask.values)[feature_name + output_name + check_extra]

    parts = []
    for yr in np.unique(ds.time.dt.year.values):
        d = ds.sel(time=str(yr))
        d = d.sel(time=d.time.dt.month.isin(CACHE_MONTHS)).load()
        if d.sizes['time'] == 0:
            continue
        if 'wcd' in d:
            d['wcd'] = d['wcd'].fillna(0).clip(min=WCD_MIN)

        # Flag variables that are zero everywhere for the whole year: that is missing data
        # stored as 0 (like the 2025 IMERG gap), not real zeros.
        for v in feature_name:
            if v != 'lsm' and float((d[v] == 0).mean()) > 0.999:
                print(f"  WARNING {yr}: '{v}' is zero everywhere — almost certainly missing data!",
                      flush=True)

        # An hour is valid only if every variable has data somewhere in the domain
        # (wcd excluded: it is legitimately NaN where there is no cloud, and was filled above).
        has = {v: d[v].notnull().any(['lat', 'lon']) for v in feature_name + output_name + check_extra if v != 'wcd'}
        for v in [v for v in check_extra if not bool(has[v].any())]:
            print(f"  NOTE {yr}: '{v}' has no data this year — not used to choose windows", flush=True)
            del has[v]
        hour_ok = xr.concat(list(has.values()), dim='v').all('v')

        rs     = f'{AGG_HOURS}h'
        X      = d[feature_name].resample(time=rs).mean()
        y      = d[output_name].resample(time=rs).sum(min_count=1)
        nhrs   = d['time'].resample(time=rs).count()            # hours present in the window
        nvalid = hour_ok.resample(time=rs).sum()                # hours with all variables present
        keep   = (nhrs == AGG_HOURS) & (nvalid == AGG_HOURS)    # complete windows only
        agg    = xr.merge([X, y]).sel(time=nhrs.time[keep])
        parts.append(agg.astype('float32'))
        n_gap = int(((nhrs == AGG_HOURS) & (nvalid < AGG_HOURS)).sum())
        why = ''
        if n_gap:                                               # which variables were missing in those windows
            full = nhrs == AGG_HOURS
            cnt = {v: int((full & (ok.resample(time=rs).sum() < AGG_HOURS)).sum()) for v, ok in has.items()}
            why = ', '.join(f'{v} {n}' for v, n in sorted(cnt.items(), key=lambda kv: -kv[1]) if n)
        print(f"  {yr}: {d.sizes['time']} hourly → {agg.sizes['time']} × {AGG_HOURS}h"
              + (f"  ({n_gap} windows dropped: missing {why})" if n_gap else ""), flush=True)
    out = xr.concat(parts, dim='time')
    out.attrs.update({k: str(v) for k, v in CACHE_KEY.items()})
    out.attrs['source_mtime'] = source_stamp()
    out.to_netcdf(PREP_PATH)
    return out

valid, reason = cache_status()
if valid:
    print(f"Loading cached {AGG_HOURS}-hourly dataset: {PREP_PATH} ({reason})", flush=True)
    ds = xr.open_dataset(PREP_PATH).load()
else:
    print(f"Rebuilding cache: {reason}", flush=True)
    ds = build_aggregated()

n_lat = (ds.sizes['lat'] // 4) * 4
n_lon = (ds.sizes['lon'] // 4) * 4
ds = ds.isel(lat=slice(0, n_lat), lon=slice(0, n_lon))
print(f"Grid {n_lat}×{n_lon}, {ds.sizes['time']} time steps", flush=True)

# --target ildn: 'ltg' becomes ILDN strokes per window in ILDN_BOX, NaN elsewhere and in windows without ILDN
MASKED = TARGET == 'ildn'         # the loss and the scores use only the cells with a target (the box)
BI = np.where((ds.lat.values >= ILDN_BOX[0] - 1e-6) & (ds.lat.values <= ILDN_BOX[1] + 1e-6))[0]
BJ = np.where((ds.lon.values >= ILDN_BOX[2] - 1e-6) & (ds.lon.values <= ILDN_BOX[3] + 1e-6))[0]
crop = (lambda a: a[:, BI][:, :, BJ]) if MASKED else (lambda a: a)      # (time, lat, lon) → the scored cells
if MASKED:
    _parts = []
    for _y in sorted(set(ds.time.dt.year.values.tolist())):
        _p = ILDN_FMT.format(year=_y)
        if not os.path.exists(_p):
            continue
        with xr.open_dataset(_p) as _f:
            _c = _f['lightning_count'].astype('float32').load()
            _a = _f['data_available'].astype('float32').load()
        _rs = f'{AGG_HOURS}h'
        _parts.append(_c.resample(time=_rs).sum().where(_a.resample(time=_rs).sum() == AGG_HOURS))   # whole windows only
    if not _parts:
        sys.exit(f"No ILDN files like {ILDN_FMT.format(year='YYYY')} — run python process_ildn.py first")
    _il = (xr.concat(_parts, dim='time').reindex(time=ds.time.values)
           .reindex(lat=ds.lat.values, lon=ds.lon.values, method='nearest', tolerance=0.01)
           .transpose('time', 'lat', 'lon').values)
    _box = np.zeros((n_lat, n_lon), bool)
    _box[np.ix_(BI, BJ)] = True
    _il[:, ~_box] = np.nan
    ds['ltg'] = xr.DataArray(_il.astype('float32'), dims=('time', 'lat', 'lon'),
                             coords={'time': ds.time, 'lat': ds.lat, 'lon': ds.lon})
    has_target = np.isfinite(crop(_il)).all(axis=(1, 2))                  # windows ILDN covers
    _yy = ds.time.dt.year.values
    print(f"ILDN target: box {len(BI)}×{len(BJ)} cells; windows with ILDN data per year: "
          + ', '.join(f"{y} {int(has_target[_yy == y].sum())}" for y in sorted(set(_yy[has_target].tolist()))),
          flush=True)

# ── 2. Year-based split ────────────────────────────────────────────────────────
assert not set(EXCLUDE_YEARS) & set(VAL_YEARS + TEST_YEARS), "excluded year also in val/test"
years     = ds.time.dt.year.values
months    = ds.time.dt.month.values
keep      = ~np.isin(years, EXCLUDE_YEARS)
if MASKED:
    keep &= has_target                               # --target ildn: only windows ILDN covers
in_train_m = np.isin(months, ACTIVE_MONTHS)          # training and validation: ACTIVE_MONTHS
in_test_m  = np.isin(months, TEST_MONTHS)            # test (and extra) years: TEST_MONTHS (the whole year)
idx_val   = np.where(keep & np.isin(years, VAL_YEARS) & in_train_m)[0]
idx_test  = np.where(keep & np.isin(years, TEST_YEARS) & in_test_m)[0]
idx_train = np.where(keep & ~np.isin(years, VAL_YEARS + TEST_YEARS) & in_train_m)[0]
if N_TRAIN_YEARS:
    _tr_years = sorted(set(years[idx_train].tolist()))
    if N_TRAIN_YEARS > len(_tr_years):
        sys.exit(f"N_TRAIN_YEARS = {N_TRAIN_YEARS}, but there are only {len(_tr_years)} training years")
    idx_train = idx_train[np.isin(years[idx_train], _tr_years[-N_TRAIN_YEARS:])]   # the most recent N

# N_LAGS > 1 or LEAD > 0: a window is used only if the windows it needs before it exist (no gap)
_t_all   = ds.time.values
_t_index = {t: i for i, t in enumerate(_t_all)}
_step    = np.timedelta64(AGG_HOURS, 'h')
def lag_sources(i):
    """Indices of the windows the model sees for window i, oldest first (None if one is missing).
    LEAD > 0: all of them LEAD windows earlier, so nothing from window i itself."""
    src = [_t_index.get(_t_all[i] - (k + LEAD) * _step) for k in range(N_LAGS - 1, -1, -1)]
    return None if any(s is None for s in src) else src
if N_LAGS > 1 or LEAD:
    _has_hist = np.array([lag_sources(i) is not None for i in range(len(_t_all))])
    n_drop = [int((~_has_hist[i]).sum()) for i in (idx_train, idx_val, idx_test)]
    idx_train, idx_val, idx_test = (i[_has_hist[i]] for i in (idx_train, idx_val, idx_test))
    print(f"N_LAGS = {N_LAGS}, LEAD = {LEAD}: windows without the {N_LAGS - 1 + LEAD} previous windows they need dropped "
          f"(train {n_drop[0]}, val {n_drop[1]}, test {n_drop[2]})", flush=True)
print(f"Excluded years: {EXCLUDE_YEARS}", flush=True)
_ml = lambda ms: 'all months' if list(ms) == list(range(1, 13)) else f"months {list(ms)}"
print(f"Splits — train: {len(idx_train)} {sorted(set(years[idx_train].tolist()))}, "
      f"val: {len(idx_val)} {VAL_YEARS} ({_ml(ACTIVE_MONTHS)}), "
      f"test: {len(idx_test)} {TEST_YEARS} ({_ml(TEST_MONTHS)})", flush=True)

obs_counts_val  = ds['ltg'].isel(time=idx_val)
obs_counts_test = ds['ltg'].isel(time=idx_test)

# ── 3. Transforms + normalisation ──────────────────────────────────────────────
ds_model = ds.copy()
for v in LOG_USED:
    ds_model[v] = np.log1p(ds_model[v].clip(min=0))
if LOG_TARGET:
    ds_model['ltg'] = np.log1p(ds_model['ltg'].clip(min=0))
else:
    ds_model['ltg'] = ds_model['ltg'].clip(min=0) if MASKED else ds_model['ltg'].clip(min=0).fillna(0)

X_tr, X_va, X_te = (ds_model[feature_name].isel(time=i) for i in (idx_train, idx_val, idx_test))
y_tr, y_va       = (ds_model[output_name].isel(time=i)  for i in (idx_train, idx_val))

# Inputs are standardised with the mean/std of the TRAINING YEARS (never validation or test years):
#   NORM = 'all'   one mean/std per input over all their months (inputs only, no lightning)
#   NORM = 'month' a mean/std per calendar month; for months the model is not trained on (Oct–Dec model
#                  tested on the whole year) they come from the training years' inputs in those months
_tr_years = sorted(set(years[idx_train].tolist()))
if MASKED:                          # --target ildn: the WWLLN models' training years, as the model fine-tuned from
    _tr_years = sorted(y for y in set(years.tolist()) if y not in WWLLN_NOT_TRAIN)
X_stats = ds_model[feature_name].isel(time=np.where(np.isin(years, _tr_years))[0])

def _every_month(by_month, overall):
    """per-month statistic for all 12 months; a month without data gets the overall value"""
    return by_month.reindex(month=np.arange(1, 13)).fillna(overall)

train_X_mean = _every_month(X_stats.groupby('time.month').mean(dim=['time', 'lat', 'lon']),
                            X_stats.mean(dim=['time', 'lat', 'lon']))
train_X_std  = _every_month(X_stats.groupby('time.month').std(dim=['time', 'lat', 'lon']),
                            X_stats.std(dim=['time', 'lat', 'lon']))
train_y_mean = _every_month(y_tr.groupby('time.month').mean(dim=['time', 'lat', 'lon']),     # lightning: training
                            y_tr.mean(dim=['time', 'lat', 'lon']))                            # windows only
train_y_std  = _every_month(y_tr.groupby('time.month').std(dim=['time', 'lat', 'lon']),
                            y_tr.std(dim=['time', 'lat', 'lon']))
if NORM == 'all':      # the same mean/std for every month (kept in the per-month form, so the code below is shared)
    _12 = np.arange(1, 13)
    train_X_mean = X_stats.mean(dim=['time', 'lat', 'lon']).expand_dims(month=_12)
    train_X_std  = X_stats.std(dim=['time', 'lat', 'lon']).expand_dims(month=_12)
    train_y_mean = y_tr.mean(dim=['time', 'lat', 'lon']).expand_dims(month=_12)
    train_y_std  = y_tr.std(dim=['time', 'lat', 'lon']).expand_dims(month=_12)

def zscore_X(d):
    return ((d.groupby('time.month') - train_X_mean).groupby('time.month') / train_X_std).fillna(0)

def zscore_y(d):
    return ((d.groupby('time.month') - train_y_mean).groupby('time.month') / train_y_std).fillna(0)

def to_tensor(d, keep_nan=False):
    arr = np.moveaxis(np.array(d.to_array()), 0, -1)
    if not keep_nan:
        arr = np.nan_to_num(arr, nan=0.0)
    return torch.tensor(arr, dtype=torch.float32).permute(0, 3, 1, 2)

# ── 3b. Hourly inputs (--hourly): every hour of the window, standardised per input, float16 on disk ──────────
HOURLY_PATH = f'{DATA_DIR}/hourly_inputs_{AGG_HOURS}h_{CACHE_SEASON}{INPUT_TAG}_f16.npy'

class HourlyX:
    """Hourly inputs of some windows, read batch by batch from the float16 array (in memory or on disk).
    X[k] → float32 tensor (n, AGG_HOURS·features, lat, lon); k: index array, tensor of indices or slice."""
    def __init__(self, arr, rows):
        self.arr, self.rows = arr, np.asarray(rows)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, k):
        if isinstance(k, torch.Tensor):
            k = k.cpu().numpy()
        r = np.atleast_1d(self.rows[k])
        order = np.argsort(r, kind='stable')                  # read in file order, then put back in the asked order
        out = np.empty((len(r),) + self.arr.shape[1:], dtype='float32')
        out[order] = self.arr[r[order]]
        return torch.from_numpy(out)

class HourlyAll:
    """all stored windows; take(idx) → HourlyX of the windows at positions idx of ds (idx_train, idx_val …)"""
    def __init__(self, arr, row_of):
        self.arr, self.row_of = arr, row_of
    def take(self, idx):
        r = self.row_of[np.asarray(idx)]
        assert (r >= 0).all(), 'a window without stored hourly inputs'
        return HourlyX(self.arr, r)

def _free_memory():
    try:
        return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (ValueError, OSError, AttributeError):
        return None

def _hours_of(t0, n):
    """the n hours of every window starting at t0 (DatetimeIndex) → (windows, n) datetime64 array"""
    return np.asarray(t0.values)[:, None] + np.arange(n) * np.timedelta64(1, 'h')

def build_hourly(need, key, meta_path):
    F, H = len(feature_name), AGG_HOURS
    lat, lon = ds.lat.values, ds.lon.values
    if not os.path.exists(DATA_PATH):
        sys.exit(f"--hourly needs the hourly file {DATA_PATH}")
    src = xr.open_dataset(DATA_PATH).sel(lat=lat, lon=lon, method='nearest', tolerance=1e-3)
    src_times = src.time.to_index()
    t_need = pd.DatetimeIndex(ds.time.values[need])
    print(f"Building the hourly inputs: {len(need)} windows × {H} h × {F} inputs → {os.path.basename(HOURLY_PATH)} "
          f"({len(need) * H * F * len(lat) * len(lon) * 2 / 1e9:.1f} GB, float16)", flush=True)
    # 1. mean and std of every input over all hours of the training years' windows (after log(1 + x)), as NORM = 'all'
    t_tr = pd.DatetimeIndex(ds.time.values[np.isin(years, _tr_years)])
    stats = {}
    for v in feature_name:
        s1 = s2 = cnt = 0.0
        for y in sorted(set(t_tr.year)):
            hrs = np.unique(_hours_of(t_tr[t_tr.year == y], H).ravel())
            pos = src_times.get_indexer(hrs)
            assert (pos >= 0).all(), f'hours of {y} missing in {DATA_PATH}'
            x = src[v].isel(time=pos).values.astype('float64')
            if v in LOG_USED:
                x = np.log1p(np.clip(x, 0, None))
            ok = np.isfinite(x)
            s1 += x[ok].sum(); s2 += (x[ok] ** 2).sum(); cnt += ok.sum()
        m = s1 / cnt
        stats[v] = (m, float(np.sqrt(max(s2 / cnt - m * m, 1e-12))))
        print(f"  {v:<34} mean {stats[v][0]:10.4g}   std {stats[v][1]:10.4g}", flush=True)
    # 2. standardised values → float16 array (windows, H·F channels: hour 0 all inputs, hour 1 all inputs, …)
    part = HOURLY_PATH + '.part'
    arr = np.lib.format.open_memmap(part, mode='w+', dtype='float16', shape=(len(need), H * F, len(lat), len(lon)))
    for y in sorted(set(t_need.year)):
        rows = np.where(t_need.year == y)[0]                 # consecutive: the windows are sorted by time
        hw = _hours_of(t_need[rows], H)
        hrs, inv = np.unique(hw.ravel(), return_inverse=True)
        pos = src_times.get_indexer(hrs)
        assert (pos >= 0).all(), f'hours of {y} missing in {DATA_PATH}'
        for f, v in enumerate(feature_name):
            x = src[v].isel(time=pos).values.astype('float32')
            if v in LOG_USED:
                x = np.log1p(np.clip(x, 0, None))
            z = np.nan_to_num((x - stats[v][0]) / stats[v][1])     # missing → 0, the training mean
            arr[rows[0]:rows[-1] + 1, f::F] = z[inv].reshape(len(rows), H, len(lat), len(lon)).astype('float16')
        print(f"  {y}: {len(rows)} windows written", flush=True)
    arr.flush(); del arr
    os.replace(part, HOURLY_PATH)
    json.dump({'key': key, 'stats': {v: list(m_s) for v, m_s in stats.items()}}, open(meta_path, 'w'), indent=1)

def hourly_inputs():
    _ex = [y for y in EXTRA_PRED_YEARS if y in set(years.tolist())]
    idx_ex = np.where(np.isin(years, _ex) & in_test_m)[0]
    need = np.unique(np.concatenate([idx_train, idx_val, idx_test, idx_ex]))
    t_need = ds.time.values[need].astype('datetime64[h]').astype('int64')
    key = {'features': list(feature_name), 'log_features': list(LOG_USED), 'agg_hours': AGG_HOURS,
           'windows': hashlib.md5(t_need.tobytes()).hexdigest(), 'norm_years': list(map(int, _tr_years)),
           'source_mtime': source_stamp(), 'grid': [float(ds.lat[0]), float(ds.lat[-1]), int(n_lat),
                                                    float(ds.lon[0]), float(ds.lon[-1]), int(n_lon)]}
    meta_path = HOURLY_PATH.replace('.npy', '.json')
    ok = (os.path.exists(HOURLY_PATH) and os.path.exists(meta_path)
          and json.load(open(meta_path)).get('key') == key)
    if ok:
        print(f"Loading the hourly inputs {os.path.basename(HOURLY_PATH)} (settings and source file unchanged)", flush=True)
    else:
        build_hourly(need, key, meta_path)
    arr = np.load(HOURLY_PATH, mmap_mode='r')
    free = _free_memory()
    if free and arr.nbytes < 0.6 * free:
        print(f"Hourly inputs: {arr.nbytes / 1e9:.1f} GB → read into memory ({free / 1e9:.0f} GB free)", flush=True)
        arr = np.array(arr)
    else:
        print(f"Hourly inputs: {arr.nbytes / 1e9:.1f} GB → read from disk batch by batch"
              + (f" ({free / 1e9:.0f} GB free memory)" if free else ''), flush=True)
    row_of = np.full(len(ds.time), -1)
    row_of[need] = np.arange(len(need))
    return HourlyAll(arr, row_of)

if HOURLY:
    HX = hourly_inputs()
    tr_X_tensor, val_X_tensor, test_X_tensor = (HX.take(i) for i in (idx_train, idx_val, idx_test))
elif N_LAGS == 1 and not LEAD:
    tr_X_tensor, val_X_tensor, test_X_tensor = (to_tensor(zscore_X(d)) for d in (X_tr, X_va, X_te))
else:
    Z_all = to_tensor(zscore_X(ds_model[feature_name]))           # every window, (time, feature, lat, lon)
    _lag_rng = np.random.default_rng(SEED)
    def stack_lags(idx):
        """(n, N_LAGS·features, lat, lon): blocks of all features, oldest window first. LAG_CONTROL: the
        earlier blocks come from random other windows of the same set (no storm history)."""
        src = np.array([lag_sources(i) for i in idx])
        if LAG_CONTROL:
            src[:, :-1] = _lag_rng.choice(idx, size=(len(idx), N_LAGS - 1))
        return torch.cat([Z_all[src[:, k]] for k in range(N_LAGS)], dim=1)
    tr_X_tensor, val_X_tensor, test_X_tensor = (stack_lags(i) for i in (idx_train, idx_val, idx_test))
if LOSS == 'poisson':
    tr_y_tensor, val_y_tensor = to_tensor(y_tr, MASKED), to_tensor(y_va, MASKED)   # raw counts (NaN = no target)
else:
    tr_y_tensor, val_y_tensor = to_tensor(zscore_y(y_tr)), to_tensor(zscore_y(y_va))

# ── 4. Model (unchanged) ───────────────────────────────────────────────────────
class SimpleCNN(nn.Module):
    def __init__(self, zdim, ydim, xdim):
        super(SimpleCNN, self).__init__()
        self.encoder0 = self.encoder_block(zdim, 32)
        self.encoder1 = self.encoder_block(32, 16)
        self.center   = self.conv_block(16, 8)
        self.decoder1 = self.decoder_block(8, 16)
        self.decoder0 = self.decoder_block(16, 32)
        self.outputs  = nn.Sequential(nn.Conv2d(32, 1, kernel_size=1, padding=0))

    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU(inplace=True))

    def encoder_block(self, in_ch, out_ch):
        return nn.Sequential(self.conv_block(in_ch, out_ch), nn.MaxPool2d(2, 2))

    def decoder_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),        nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        c  = self.center(e1)
        d1 = self.decoder1(c)
        d0 = self.decoder0(d1)
        return self.outputs(d0)     # poisson: log(expected strokes) | log_mse: z-scored log1p

N_IN = len(feature_name) * N_LAGS * (AGG_HOURS if HOURLY else 1)      # input channels
model = SimpleCNN(N_IN, n_lat, n_lon).to(DEVICE)

if LOSS == 'poisson':
    # Start from the domain-mean rate so early training isn't spent learning the overall level
    with torch.no_grad():
        model.outputs[0].bias.fill_(math.log(max(float(torch.nanmean(tr_y_tensor)), 1e-3)))
    # full=True adds the log(y!) term: constant w.r.t. the model (same gradients, same training),
    # but makes the loss a true negative log-likelihood (≥ 0) instead of an arbitrary-offset negative number
    _poisson = nn.PoissonNLLLoss(log_input=True, full=True)
    if MASKED:                                   # only the cells with ILDN data (the box) count
        def criterion(out, y):
            m = torch.isfinite(y)
            return _poisson(out.clamp(-20, 12)[m], y[m])
    else:
        criterion = lambda out, y: _poisson(out.clamp(-20, 12), y)
else:
    criterion = nn.MSELoss()

LR_USED = LR
BASE_TRAINED_AT = None
if FINETUNE:
    if not (os.path.exists(BASE_CKPT_PATH) and os.path.exists(BASE_CKPT_PATH + '.json')):
        _opt = ' '.join(([f'--inputs {INPUTS}'] if INPUTS != 'ours' else []) + ([f'--seed {SEED}'] if SEED != 13 else []))
        sys.exit(f"--finetune: the WWLLN model {os.path.basename(BASE_CKPT_PATH)} is not there — train it first: "
                 f"python train_unet.py {_opt}")
    _bm = json.load(open(BASE_CKPT_PATH + '.json'))
    _diff = [k for k, v in (('features', list(feature_name)), ('n_lags', N_LAGS), ('norm', NORM),
                            ('agg_hours', AGG_HOURS), ('loss', LOSS), ('train_years', _tr_years))
             if _bm.get(k) != v]
    if _diff:
        sys.exit(f"--finetune: the WWLLN model {os.path.basename(BASE_CKPT_PATH)} was made with other settings "
                 f"({_diff}); retrain it first")
    model.load_state_dict(torch.load(BASE_CKPT_PATH, map_location=DEVICE))
    BASE_TRAINED_AT = _bm.get('trained_at')
    LR_USED = FT_LR
    if FT_LAST:                     # freeze everything except the last FT_LAST blocks
        _train_blocks = UNET_BLOCKS[-FT_LAST:]
        for _name, _par in model.named_parameters():
            _par.requires_grad = _name.split('.')[0] in _train_blocks
        LR_USED = FT_LAST_LR
        _n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _n_all = sum(p.numel() for p in model.parameters())
        print(f"Fine-tuning only {_train_blocks}: {_n_tr:,} of {_n_all:,} numbers can change, the rest are frozen",
              flush=True)
    print(f"Fine-tuning: starting from {os.path.basename(BASE_CKPT_PATH)} (trained {BASE_TRAINED_AT}), "
          f"learning rate {LR_USED:g}", flush=True)
optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR_USED)

# ── 5. Training ────────────────────────────────────────────────────────────────
def train(model, train_inputs, train_targets, val_inputs, val_targets):
    best_val_loss, patience_counter, best_epoch = float('inf'), 0, 0
    history = []                                   # [epoch, train loss, val loss] — saved with the checkpoint

    def _val_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(val_inputs), BATCH_SIZE):
                xb, yb = val_inputs[i:i + BATCH_SIZE].to(DEVICE), val_targets[i:i + BATCH_SIZE].to(DEVICE)
                tot += criterion(model(xb), yb).item() * len(xb); n += len(xb)
        return tot / n

    if FINETUNE:   # the WWLLN model itself is the first candidate: fine-tuning replaces it only if val loss improves
        best_val_loss = _val_loss()
        print(f'Epoch 0 (the WWLLN model, before fine-tuning), Val loss: {best_val_loss:.4f}', flush=True)
        history.append([0, None, round(best_val_loss, 6)])
        torch.save(model.state_dict(), CKPT_PATH)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(train_inputs))
        tr_loss, n = 0.0, 0
        for i in range(0, len(train_inputs), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            loss = criterion(model(train_inputs[idx].to(DEVICE)), train_targets[idx].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            tr_loss += loss.item() * len(idx); n += len(idx)
        tr_loss /= n

        va_loss = _val_loss()
        print(f'Epoch {epoch+1}/{EPOCHS}, Train loss: {tr_loss:.4f}, Val loss: {va_loss:.4f}', flush=True)
        history.append([epoch + 1, round(tr_loss, 6), round(va_loss, 6)])

        if va_loss < best_val_loss:
            best_val_loss, patience_counter, best_epoch = va_loss, 0, epoch + 1
            torch.save(model.state_dict(), CKPT_PATH)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}", flush=True)
                break
    if FINETUNE and best_epoch == 0:
        print("Fine-tuning never lowered the validation loss: the checkpoint is the WWLLN model itself", flush=True)
    return {'best_epoch': best_epoch, 'epochs_run': epoch + 1, 'best_val_loss': round(best_val_loss, 6),
            'history': history}

# The checkpoint gets a small JSON "passport" with the years and inputs it was trained on, so a
# checkpoint can never silently be reused with a different split (e.g. one that saw today's test years).
TRAIN_YEARS = sorted(set(years[idx_train].tolist()))
CKPT_META_PATH = CKPT_PATH + '.json'
try:
    import inspect
    _model_md5 = hashlib.md5(inspect.getsource(SimpleCNN).encode()).hexdigest()[:8]
except (OSError, TypeError):
    _model_md5 = 'unknown'
run_meta = {'train_years': TRAIN_YEARS, 'val_years': list(VAL_YEARS), 'test_years': list(TEST_YEARS),
            'excluded_years': list(EXCLUDE_YEARS), 'features': list(feature_name), 'loss': LOSS,
            'log_features': list(LOG_USED), 'agg_hours': AGG_HOURS, 'months': list(ACTIVE_MONTHS),
            'test_months': list(TEST_MONTHS), 'norm': NORM, 'n_lags': N_LAGS, 'lag_control': bool(LAG_CONTROL),
            'lead': LEAD, 'hourly': bool(HOURLY),
            'hyperparams': {'seed': SEED, 'batch_size': BATCH_SIZE, 'max_epochs': EPOCHS, 'patience': PATIENCE,
                            'lr': LR_USED, 'grad_clip': GRAD_CLIP},
            'model': {'name': type(model).__name__, 'source_md5': _model_md5,
                      'n_params': sum(p.numel() for p in model.parameters())},
            'target': TARGET, 'finetuned_from': BASE_TRAINED_AT,
            'init': 'scratch' if not FINETUNE else 'finetune' + (f'_last{FT_LAST}' if FT_LAST else ''),
            'ildn_box': list(ILDN_BOX) if MASKED else None, 'norm_years': _tr_years}

if RETRAIN or not os.path.exists(CKPT_PATH):
    run_meta['training'] = train(model, tr_X_tensor, tr_y_tensor, val_X_tensor, val_y_tensor)
    run_meta['trained_at'] = datetime.datetime.now().isoformat(timespec='seconds')
    with open(CKPT_META_PATH, 'w') as f:
        json.dump(run_meta, f, indent=1)
else:
    if not os.path.exists(CKPT_META_PATH):
        sys.exit(f"RETRAIN=False but {CKPT_PATH} has no record of what it was trained on "
                 f"(made by an older version). Set RETRAIN = True once.")
    saved_meta = json.load(open(CKPT_META_PATH))
    leaked = set(saved_meta['train_years']) & set(VAL_YEARS + TEST_YEARS)
    if leaked:
        sys.exit(f"Refusing to reuse {CKPT_PATH}: it was trained on {sorted(leaked)}, which are now "
                 f"validation/test years (data leakage). Set RETRAIN = True.")
    changed = [k for k in ('train_years', 'features', 'loss', 'log_features', 'agg_hours', 'months')
               if saved_meta.get(k) != run_meta[k]]
    changed += [k for k, default in (('n_lags', 1), ('lag_control', False), ('norm', 'month'), ('hourly', False),
                                     ('target', 'wwlln'), ('init', 'scratch'), ('finetuned_from', None))
                if saved_meta.get(k, default) != run_meta[k]]
    if changed:
        sys.exit(f"Refusing to reuse {CKPT_PATH}: settings changed since it was trained ({changed}). "
                 f"Set RETRAIN = True.")
    run_meta['trained_at'] = saved_meta.get('trained_at')
    # the reused model was trained with the settings in its passport, not necessarily today's
    for k in ('hyperparams', 'model', 'training'):
        run_meta[k] = saved_meta.get(k, 'unknown (checkpoint made by an older version)')
    _saved_md5 = saved_meta['model'].get('source_md5') if isinstance(saved_meta.get('model'), dict) else 'unknown'
    if 'unknown' not in (_saved_md5, _model_md5) and _saved_md5 != _model_md5:
        sys.exit(f"Refusing to reuse {CKPT_PATH}: the SimpleCNN code changed since it was trained. Set RETRAIN = True.")
    print(f"RETRAIN=False → reusing checkpoint trained {run_meta['trained_at']} on {TRAIN_YEARS}", flush=True)

# ── 6. Predictions in stroke counts ────────────────────────────────────────────
print("Loading best checkpoint...", flush=True)
model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
model.eval()

def predict_raw(X_tensor):
    with torch.no_grad():
        parts = [model(X_tensor[i:i + BATCH_SIZE].to(DEVICE)).cpu()
                 for i in range(0, len(X_tensor), BATCH_SIZE)]
    return torch.cat(parts, dim=0).numpy().squeeze(1)

def to_counts(raw, ref_da):
    """Model output → expected strokes per window."""
    if LOSS == 'poisson':
        return np.exp(np.clip(raw, -20, 12))
    da = xr.DataArray(raw, dims=['time', 'lat', 'lon'],
                      coords={'time': ref_da.time.values, 'lat': ref_da.lat.values, 'lon': ref_da.lon.values})
    if LOSS == 'mse' and MSE_UNNORM == 'jones':
        # Jones et al.: standardise the predictions by their own mean/std over this whole set,
        # then give them the training mean/std of each month
        da = (da - da.mean()) / da.std()
    t = ((da.groupby('time.month') * train_y_std['ltg']).groupby('time.month') + train_y_mean['ltg']).clip(min=0)
    return (np.expm1(t) if LOG_TARGET else t).values

pred_val_raw  = to_counts(predict_raw(val_X_tensor),  obs_counts_val)
pred_test_raw = to_counts(predict_raw(test_X_tensor), obs_counts_test)

# ── 7. Quantile-mapping calibration (fit on VALIDATION year only) ──────────────
def fit_quantile_map(pred, obs):
    # dense probabilities in the upper tail, where all the lightning lives
    probs = np.unique(np.concatenate([np.linspace(0, 0.9, 200), 1 - np.logspace(-6, -1, 2000)]))
    qp = np.quantile(pred.ravel(), probs)
    qo = np.quantile(np.nan_to_num(obs).ravel(), probs)
    qp = np.maximum.accumulate(qp) + np.arange(len(qp)) * 1e-12     # strictly increasing for interp
    return qp, qo

if CALIBRATE:
    qp, qo = fit_quantile_map(crop(pred_val_raw), crop(obs_counts_val.values))
    pred_test = np.interp(pred_test_raw, qp, qo).reshape(pred_test_raw.shape)
    print(f"Quantile mapping fitted on {VAL_YEARS}" + (' (ILDN box)' if MASKED else '') + ": "
          f"val mean pred {crop(pred_val_raw).mean():.3f} → obs {np.nanmean(crop(obs_counts_val.values)):.3f}", flush=True)
else:
    pred_test = pred_test_raw

# ── 8. Save ────────────────────────────────────────────────────────────────────
dims   = ['time', 'lat', 'lon']
loss_desc = {'poisson': 'Poisson NLL on raw strokes (predicts mean)',
             'mse':     f'MSE on z-scored strokes (Jones et al.; {MSE_UNNORM} un-normalisation)',
             'log_mse': 'MSE on z-scored log1p(strokes)'}[LOSS]
calib_desc = f'quantile mapping fitted on {VAL_YEARS}' if CALIBRATE else 'none'

def save_predictions(path, pred, pred_raw, obs, extra_attrs=None):
    coords = {'time': obs.time.values, 'lat': obs.lat.values, 'lon': obs.lon.values}
    data_vars = {
        'pred_count':     xr.DataArray(pred.astype('float32'), dims=dims, coords=coords,
                                       attrs={'description': f'predicted strokes per {AGG_HOURS} h '
                                                             f'(calibration: {calib_desc})'}),
        'pred_count_raw': xr.DataArray(pred_raw.astype('float32'), dims=dims, coords=coords,
                                       attrs={'description': 'model output before calibration'}),
        'obs_count':      obs.astype('float32'),
    }
    if LOSS == 'poisson':
        data_vars['pred_prob'] = xr.DataArray((1 - np.exp(-pred_raw)).astype('float32'), dims=dims,
                                              coords=coords,
                                              attrs={'description': 'P(at least 1 stroke) = 1 - exp(-rate)'})
    ds_out = xr.Dataset(data_vars, attrs={
        'agg_hours': AGG_HOURS, 'loss': LOSS, 'loss_desc': loss_desc, 'calibration': calib_desc,
        'mse_unnorm': MSE_UNNORM if LOSS == 'mse' else 'n/a',
        'log_target': int(LOG_TARGET), 'val_years': str(VAL_YEARS), 'test_years': str(TEST_YEARS),
        'excluded_years': str(EXCLUDE_YEARS),
        'train_years': json.dumps(TRAIN_YEARS), 'features': json.dumps(list(feature_name)),
        'ckpt_trained_at': str(run_meta.get('trained_at')),
        # full configuration, so the figure scripts can label the run and keep different set-ups apart
        'run_name': RUN_NAME, 'log_features': json.dumps(list(LOG_USED)), 'months': json.dumps(ACTIVE_MONTHS),
        'test_months': json.dumps(TEST_MONTHS), 'norm': NORM,
        'domain': json.dumps([LAT_MIN, LAT_MAX, LON_MIN, LON_MAX]), 'wcd_min': WCD_MIN,
        'fss_threshold': FSS_THRESHOLD, 'fss_window': FSS_WINDOW,
        'hyperparams': json.dumps(run_meta['hyperparams']), 'model': json.dumps(run_meta['model']),
        'training': json.dumps(run_meta.get('training')), 'run_tag': RUN_TAG, 'seed': SEED,
        'n_lags': N_LAGS, 'lag_control': int(LAG_CONTROL), 'lead': LEAD, 'target': TARGET,
        'hourly_inputs': int(HOURLY),
        **({'gui_config': json.dumps(_CONFIG)} if _CONFIG else {}),
        **({'ildn_box': json.dumps(list(ILDN_BOX)), 'init': run_meta.get('init')} if MASKED else {}),
        **(extra_attrs or {})})
    ds_out.to_netcdf(path)
    print(f"Saved → {path}", flush=True)

save_predictions(OUT_PATH, pred_test, pred_test_raw, obs_counts_test)

# ── 8b. Extra held-out years (never used for training/validation), e.g. 2023 for ildn_eval.py ──
extra_years = [y for y in EXTRA_PRED_YEARS if y in set(years.tolist())]
missing_extra = sorted(set(EXTRA_PRED_YEARS) - set(extra_years))
if missing_extra:
    print(f"EXTRA_PRED_YEARS {missing_extra}: no complete {AGG_HOURS}-h windows in the data — skipped", flush=True)
if extra_years:
    idx_extra   = np.where(np.isin(years, extra_years) & in_test_m)[0]
    if N_LAGS > 1 or LEAD:
        idx_extra = idx_extra[_has_hist[idx_extra]]
    obs_extra   = ds['ltg'].isel(time=idx_extra)
    extra_X     = (HX.take(idx_extra) if HOURLY
                   else to_tensor(zscore_X(ds_model[feature_name].isel(time=idx_extra))) if N_LAGS == 1 and not LEAD
                   else stack_lags(idx_extra))
    pred_ex_raw = to_counts(predict_raw(extra_X), obs_extra)
    pred_ex     = np.interp(pred_ex_raw, qp, qo).reshape(pred_ex_raw.shape) if CALIBRATE else pred_ex_raw
    save_predictions(EXTRA_PATH, pred_ex, pred_ex_raw, obs_extra,
                     {'prediction_years': json.dumps(extra_years),
                      'note': 'extra held-out years (excluded from training and validation)'})
elif os.path.exists(EXTRA_PATH):
    os.remove(EXTRA_PATH)          # don't leave predictions from an older model lying around

# ── 9. Metrics (raw and calibrated) ────────────────────────────────────────────
obs_np = crop(np.nan_to_num(obs_counts_test.values.astype('float32')))     # --target ildn: the box only

def compute_fss(obs, pred, threshold=FSS_THRESHOLD, window_size=FSS_WINDOW):
    ob = (obs >= threshold).astype(float); pb = (pred >= threshold).astype(float)
    of = uniform_filter(ob, size=window_size, mode='constant', cval=0)
    pf = uniform_filter(pb, size=window_size, mode='constant', cval=0)
    den = np.sum(pf ** 2 + of ** 2)
    return np.nan if den == 0 else 1 - np.sum((pf - of) ** 2) / den

def report(pred, name):
    o, p = obs_np.ravel(), pred.ravel()
    clim_o, clim_p = obs_np.mean(0).ravel(), pred.mean(0).ravel()
    fss = np.array([compute_fss(obs_np[i], pred[i]) for i in range(len(obs_np))])
    print(f"\n  [{name}]")
    print(f"  Mean strokes obs / pred   : {o.mean():.3f} / {p.mean():.3f}  (ratio {p.mean() / max(o.mean(), 1e-9):.2f})")
    print(f"  Event rate obs / pred     : {(o >= FSS_THRESHOLD).mean():.4f} / {(p >= FSS_THRESHOLD).mean():.4f}")
    print(f"  R² per-cell climatology   : {r2_score(clim_o, clim_p):.3f}  (r = {pearsonr(clim_o, clim_p)[0]:.3f})")
    print(f"  R² all pixels (log1p)     : {r2_score(np.log1p(o), np.log1p(p)):.3f}")
    print(f"  Mean FSS (3×3, ≥1)        : {np.nanmean(fss):.3f}")

def fss_windows(obs, pred, w):
    """FSS of every window (≥ FSS_THRESHOLD strokes, w × w cells); NaN where neither field has an event."""
    ob = (obs >= FSS_THRESHOLD).astype('float32'); pb = (pred >= FSS_THRESHOLD).astype('float32')
    of = uniform_filter(ob, size=(1, w, w), mode='constant'); pf = uniform_filter(pb, size=(1, w, w), mode='constant')
    num, den = ((pf - of) ** 2).sum((1, 2)), (pf ** 2 + of ** 2).sum((1, 2))
    out = np.full(len(obs), np.nan); ok = den > 0
    out[ok] = 1 - num[ok] / den[ok]
    return out

def block_ci(vals, times, days=7, n=1000):
    """95 % interval of the mean, resampling whole 7-day blocks (storms last days)."""
    ok = np.isfinite(vals)
    if ok.sum() < 3:
        return np.nan, np.nan
    t = pd.DatetimeIndex(times)[ok]
    blk = np.asarray((t - t.min()).days // days)
    ub, inv = np.unique(blk, return_inverse=True)
    sums, cnt = np.bincount(inv, vals[ok]), np.bincount(inv).astype(float)
    pick = np.random.default_rng(0).integers(0, len(ub), (n, len(ub)))
    return tuple(np.percentile(sums[pick].sum(1) / cnt[pick].sum(1), [2.5, 97.5]))

pred_val = np.interp(pred_val_raw, qp, qo).reshape(pred_val_raw.shape) if CALIBRATE else pred_val_raw
save_predictions(VAL_PRED_PATH, pred_val, pred_val_raw, obs_counts_val,
                 {'role': 'validation', 'scored_years': json.dumps(VAL_YEARS),
                  'note': 'validation years: used for early stopping and calibration (graphs: thesis_figures.py --val)'})
obs_val_np = crop(np.nan_to_num(obs_counts_val.values.astype('float32')))   # --target ildn: the box only
vt = pd.DatetimeIndex(obs_counts_val.time.values)
fv = {w: fss_windows(obs_val_np, crop(pred_val), w) for w in (1, 3, 5)}
print(f"\n{'='*66}\n  VALIDATION  {VAL_YEARS}  — FSS of the {'calibrated' if CALIBRATE else 'raw'} output, ≥ "
      f"{FSS_THRESHOLD:g} stroke per {AGG_HOURS} h" + (f"\n  truth: ILDN ground strokes in the box {ILDN_BOX}" if MASKED else '')
      + f"\n  (choose settings on these numbers; the test year stays unseen)"
      f"\n{'='*66}\n            1×1      3×3  (95% CI)          5×5")
val_rows = {}
for label, sel in [(str(y), vt.year == y) for y in VAL_YEARS] + ([('both', np.ones(len(vt), bool))]
                                                                 if len(VAL_YEARS) > 1 else []):
    m = {w: float(np.nanmean(fv[w][sel])) for w in (1, 3, 5)}
    lo, hi = block_ci(fv[3][sel], vt[sel])
    val_rows[label] = (m, lo, hi)
    print(f"  {label:6s}   {m[1]:.3f}    {m[3]:.3f}  ({lo:.3f}–{hi:.3f})    {m[5]:.3f}")
if len(set(vt.month)) > 4:
    seasons = [('DJF', (12, 1, 2)), ('MAM', (3, 4, 5)), ('JJA', (6, 7, 8)), ('SON', (9, 10, 11))]
    print("  3×3 by season:  " + '   '.join(f"{n} {np.nanmean(fv[3][np.isin(vt.month, ms)]):.3f}"
                                           for n, ms in seasons if np.isin(vt.month, ms).any()))
    # frequency bias: lightning cells (≥ threshold) predicted ÷ observed. 1 = the right number of events;
    # > 1 too many (false alarms), < 1 too few (misses). FSS drops when this is far from 1.
    _ob, _pr = obs_val_np >= FSS_THRESHOLD, crop(pred_val) >= FSS_THRESHOLD
    print("  lightning cells predicted ÷ observed (1 = right number):  " + '   '.join(
        f"{n} {_pr[np.isin(vt.month, ms)].sum() / max(_ob[np.isin(vt.month, ms)].sum(), 1):.2f}"
        for n, ms in seasons if np.isin(vt.month, ms).any()))
# ── Mean and pooled FSS for the model and its baselines (validation here, the test year with --show-test) ──
def fss_nd(obs, pred, w):
    """per-window FSS parts: error and the largest possible error (≥ FSS_THRESHOLD, w × w cells)"""
    ob = (obs >= FSS_THRESHOLD).astype('float32'); pb = (pred >= FSS_THRESHOLD).astype('float32')
    of = uniform_filter(ob, size=(1, w, w), mode='constant'); pf = uniform_filter(pb, size=(1, w, w), mode='constant')
    return ((pf - of) ** 2).sum((1, 2)), (pf ** 2 + of ** 2).sum((1, 2))

def fss_mean_pooled(obs, pred, w, sel=None):
    """mean FSS (every window counts the same) and pooled FSS (errors of all windows added up, then divided once)"""
    num, den = fss_nd(obs, pred, w)
    if sel is not None:
        num, den = num[sel], den[sel]
    ok = den > 0
    return (float(np.mean(1 - num[ok] / den[ok])) if ok.any() else np.nan,
            float(1 - num.sum() / den.sum()) if den.sum() > 0 else np.nan)

SIZE_BINS = [(1, 10, '1–9'), (10, 100, '10–99'), (100, 1000, '100–999'), (1000, np.inf, '≥1000')]

def comparison_table(obs, fields, what):
    """obs and fields: (time, lat, lon) arrays of the scored cells; fields: name → calibrated estimate."""
    print(f"\n  {what}: mean FSS (every window counts the same) and pooled FSS (all windows added up)")
    print(f"  {'':24s}{'mean FSS':^21s}   {'pooled FSS':^21s}")
    print(f"  {'':24s}" + ''.join(f'{f"{w}×{w}":>7s}' for w in (1, 3, 5)) + '   '
          + ''.join(f'{f"{w}×{w}":>7s}' for w in (1, 3, 5)))
    for name, est in fields.items():
        mp = {w: fss_mean_pooled(obs, est, w) for w in (1, 3, 5)}
        print(f"  {name:24s}" + ''.join(f"{mp[w][0]:7.3f}" for w in (1, 3, 5)) + '   '
              + ''.join(f"{mp[w][1]:7.3f}" for w in (1, 3, 5)))
    if MASKED:          # by storm size: windows grouped by ILDN strokes in the box
        tot = obs.sum(axis=(1, 2))
        print(f"  by storm size — FSS 3×3 mean / pooled; windows grouped by ILDN strokes in the box:")
        print(f"  {'strokes':>9s}{'windows':>9s}{'% strokes':>11s}   " + ''.join(f'{n:>23s}' for n in fields))
        for a, b, lab in SIZE_BINS + [(0, np.inf, 'all')]:
            sel = (tot >= a) & (tot < b)
            if not sel.any():
                continue
            print(f"  {lab:>9s}{int(sel.sum()):9d}{100 * tot[sel].sum() / max(tot.sum(), 1):10.1f}%   " + ''.join(
                '{:>23s}'.format('{:.3f} / {:.3f}'.format(*fss_mean_pooled(obs, est, 3, sel))) for est in fields.values()))

def _cal(est_val, est_other_list):
    """quantile-map a baseline the way the model is calibrated: fitted on the validation windows (scored cells)"""
    if not CALIBRATE:
        return [est_val] + list(est_other_list)
    q = fit_quantile_map(crop(est_val), crop(obs_counts_val.values))
    return [np.interp(e, *q).reshape(e.shape) for e in [est_val] + list(est_other_list)]

BASELINES = {}          # name → (validation estimate, test estimate), both calibrated like the model
if 'cape' in ds and 'precipitation' in ds:
    def _cp(idx):
        return (np.nan_to_num(ds['cape'].transpose('time', 'lat', 'lon').values[idx]).clip(min=0)
                * np.nan_to_num(ds['precipitation'].transpose('time', 'lat', 'lon').values[idx]).clip(min=0)
                ).astype('float32')
    BASELINES['CAPE × P'] = tuple(_cal(_cp(idx_val), [_cp(idx_test)]))
if MASKED and os.path.exists(BASE_CKPT_PATH) and os.path.exists(BASE_CKPT_PATH + '.json'):
    _bm = json.load(open(BASE_CKPT_PATH + '.json'))
    if _bm.get('features') == list(feature_name) and _bm.get('n_lags', 1) == N_LAGS:
        _base = SimpleCNN(len(feature_name) * N_LAGS, n_lat, n_lon).to(DEVICE)
        _base.load_state_dict(torch.load(BASE_CKPT_PATH, map_location=DEVICE))
        _base.eval()
        def _bpred(X):
            with torch.no_grad():
                return torch.cat([_base(X[i:i + BATCH_SIZE].to(DEVICE)).cpu()
                                  for i in range(0, len(X), BATCH_SIZE)]).numpy().squeeze(1)
        BASELINES['WWLLN model (no ILDN)'] = tuple(_cal(to_counts(_bpred(val_X_tensor), obs_counts_val),
                                                        [to_counts(_bpred(test_X_tensor), obs_counts_test)]))
    else:
        print(f"  ({os.path.basename(BASE_CKPT_PATH)} has other inputs — no WWLLN-model comparison)")
if MASKED and BASELINES:   # save the baselines' test predictions (calibrated like the model) for the thesis figures
    _bnames = {'CAPE × P': 'base_cape_p', 'WWLLN model (no ILDN)': 'base_wwlln_unet'}
    with xr.open_dataset(OUT_PATH) as _o:
        _o = _o.load()
    for _k, (_bv, _bt) in BASELINES.items():
        if _k in _bnames:
            _o[_bnames[_k]] = xr.DataArray(np.asarray(_bt, dtype='float32'), dims=dims,
                                           coords={'time': _o.time, 'lat': _o.lat, 'lon': _o.lon},
                                           attrs={'description': f'{_k}: predicted strokes per {AGG_HOURS} h, '
                                                                 f'calibrated like the model ({calib_desc})'})
    _o.to_netcdf(OUT_PATH + '.tmp')
    os.replace(OUT_PATH + '.tmp', OUT_PATH)
    print(f"  baselines {[k for k in BASELINES if k in _bnames]} added to {os.path.basename(OUT_PATH)}", flush=True)
comparison_table(obs_val_np, {'U-Net': crop(pred_val), **{k: crop(v[0]) for k, v in BASELINES.items()}},
                 f"Validation {VAL_YEARS}" + (' — truth: ILDN in the box' if MASKED else ' — truth: WWLLN'))
print(f"{'='*66}", flush=True)

# one line per run in data/validation_log.csv, so experiments can be compared later
m, lo, hi = val_rows['both' if len(VAL_YEARS) > 1 else str(VAL_YEARS[0])]
_log = os.path.join(DATA_DIR, 'validation_log.csv')
_new = not os.path.exists(_log)
with open(_log, 'a') as fh:
    if _new:
        fh.write('date,run,months,val_years,fss_1x1,fss_3x3,ci_low,ci_high,fss_5x5,best_epoch\n')
    _tr = run_meta.get('training') if isinstance(run_meta.get('training'), dict) else {}
    fh.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M},{RUN_NAME}_{SEASON} (norm {NORM}),{' '.join(map(str, ACTIVE_MONTHS))},"
             f"{' '.join(map(str, VAL_YEARS))},{m[1]:.4f},{m[3]:.4f},{lo:.4f},{hi:.4f},{m[5]:.4f},"
             f"{_tr.get('best_epoch', '')}\n")
print(f"  (added to {_log})", flush=True)

if SHOW_TEST:
    print(f"\n{'='*58}\n  TEST SET  {TEST_YEARS}  — LOSS={LOSS}\n{'='*58}")
    report(crop(pred_test_raw), 'raw model output')
    if CALIBRATE:
        report(crop(pred_test), 'quantile-mapped')
    comparison_table(obs_np, {'U-Net': crop(pred_test), **{k: crop(v[1]) for k, v in BASELINES.items()}},
                     f"TEST {TEST_YEARS}" + (' — truth: ILDN in the box' if MASKED else ' — truth: WWLLN'))
    print(f"{'='*58}", flush=True)
else:
    print(f"\n  Test year(s) {TEST_YEARS}: predictions saved, scores not shown. Print them once, with the final "
          f"model: python train_unet.py --show-test", flush=True)