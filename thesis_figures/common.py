"""
thesis_figures/common.py — settings, data loading and helpers shared by every figure and table.
Each figure / table has its own file in this folder; run them with python -m thesis_figures (see
__init__.py). The notes below apply to all of them.

Run on EC2 from the repo folder, after train_unet.py has written its predictions:

    python -m thesis_figures                      # everything whose inputs exist
    python -m thesis_figures --only F4 F5 T3      # some items only
    python -m thesis_figures --list               # every item and whether its inputs exist
    python -m thesis_figures --audit-log audit_log.txt
        audit_log.txt : the printed output of audit.py         (python audit.py | tee audit_log.txt)
        --train-log train_log.txt only for models trained before the loss history was saved

    python -m thesis_figures --months 10 11 12    # the Oct–Dec run (default: ACTIVE_MONTHS of train_unet.py)
    python -m thesis_figures --eval-months 10 11 12   # whole-year model, scored on Oct–Dec only (to compare
                                                      # it with the Oct–Dec model on the same windows)

Outputs (folder figures/thesis/ for the Oct–Dec run; figures/thesis_ALL/ for the whole year;
figures/thesis_ALL_evalOND/ with --eval-months 10 11 12):
    F01_…pdf / .png     main figures            (PDF for LaTeX, PNG for a quick look)
    A1_…, O2_…          appendix and optional figures
    tables/T1_….tex     tables for LaTeX (booktabs), plus .csv
    captions.md         a draft caption with the key numbers for every item made
    thesis_numbers.json all numbers in one place (handy for the abstract and the text)

Items whose inputs don't exist yet (new experiments) are skipped with a message saying what is missing.
Nothing in the data folder is changed.

Conventions used in every figure
  • one colour per model (COL below), colour-blind safe (Okabe–Ito)
  • lightning amounts on maps / scatter plots in strokes km⁻² yr⁻¹ (for a season: the rate during that
    season, as in Jones et al. 2026); case studies in strokes per cell per window
  • more than 4 months (whole year): "by month" panels are grouped by season (DJF, MAM, JJA, SON)
  • skill = FSS for "≥ 1 stroke per window" in a 3 × 3-cell neighbourhood unless stated
  • 95 % confidence intervals from a block bootstrap over BLOCK_DAYS-day blocks (storms last days,
    so single windows are not independent)
  • two versions of every model, each where it fits:
      - calibrated (quantile-mapped on the validation year) for yes/no event scores: FSS, CSI, POD, case studies.
        Quantile mapping onto whole stroke counts (~96 % zeros) turns most low values into exact 0 and the rest
        into values near 1, 2, 3 … — right for "is there lightning?", wrong for averages and rankings.
      - expected strokes (U-Net: the Poisson rate before calibration; CAPE × P: its fitted constant) for
        everything that averages or ranks amounts: mean maps, bias, land/sea, domain totals, ILDN, all-pixels.
  • differences between two models are tested on the per-window difference (paired bootstrap), because all
    models share the same easy and hard days; the interval of one model alone is much wider
  • no titles inside figures and no run-id footers — the caption says what a figure shows

Inputs for figures that need extra runs — train_unet.py makes them with command-line options and names
the files itself (the settings in train_unet.py stay at the main run):
  F13 storm history:   python train_unet.py --lags 3                 (+ --seed 14, --seed 15 for more seeds)
                       python train_unet.py --lags 3 --lag-control   (control: same inputs, no storm history)
                       python train_unet.py --seed 14 / --seed 15    (more seeds of the normal model)
  O2  learning curve:  python train_unet.py --train-years 2 / 4 / 6
  A4  training curves: read from the predictions file (models trained with the current train_unet.py),
                       otherwise from --train-log
  A5  robustness:      python audit.py | tee audit_log.txt   →   --audit-log audit_log.txt
File names and patterns ({season} = OND, ALL …, the season of the run; {stag} = '' for OND, else _ALL …):
  F3  ablation:        ABLATION below. Each step reads its own predictions file if it exists; otherwise
                       it falls back to the FSS stored in figures/_old/<run folder>/run_summary.json
                       (shown as open markers, without a confidence interval).
  F13 storm history:   LAG_RUNS below (predictions of the 3-window model, extra seeds, control run) and
                       LAG_CKPT for the per-time-slot importance panel.
  O1  per-cell model:  PERCELL_FILE. When it exists it is added to F4, F7 and T3 automatically.
  O2  learning curve:  LEARNING_CURVE_FILES.
"""
import argparse, ast, glob, json, os, re, sys, traceback, warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter
from scipy.stats import pearsonr, spearmanr, ttest_1samp

warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repo folder

# ═════════════════════════════════════════════════════════════════════════════════════════════
# Settings
# ═════════════════════════════════════════════════════════════════════════════════════════════
OUT_DIR      = os.path.join(HERE, 'figures', 'thesis')
OLD_FIG_DIR  = os.path.join(HERE, 'figures', '_old')       # earlier figure folders (run_summary.json)
TRAIN_SCRIPT = os.path.join(HERE, 'train_unet.py')

THR, WIN     = 1.0, 3                    # event = ≥ 1 stroke per window; FSS neighbourhood 3 × 3 cells
SCALES       = [1, 3, 5, 7, 9, 13, 17, 25]   # neighbourhood sizes (cells) for F4 / F13
INTENSITY_BINS = [(1, 10), (10, 100), (100, np.inf)]   # strokes per cell per window, F7 (Jones-style MFSS)
TAIL_PCT     = 95                        # F7b: the most active (100 − TAIL_PCT) % of windows
BLOCK_DAYS   = 7                         # bootstrap block length (days)
N_BOOT       = 1000
N_CASES      = 3                         # F10 case studies (A6 shows the next N_MORE_CASES)
N_MORE_CASES = 6
N_PERM       = 5                         # F11 repeats of each permutation
ILDN_BOX     = (30.0, 34.5, 32.0, 36.5)  # lat_min, lat_max, lon_min, lon_max (same as ildn_eval.py)
ILDN_GLOB    = 'ildn_on_era5_grid_*.nc'  # ILDN ground strokes, hourly on the 0.25° grid (process_ildn.py)
# more runs compared with ILDN (F12, T5): {name: predictions file}; {base} and {season} come from --pred, e.g.
# unet_12h_poisson_inoursburqir + _ildnft + _ALL_predictions.nc = the model fine-tuned on ILDN
# (train_unet.py --target ildn --finetune). Missing files are left out.
# ILDN runs: (validation year, test year), as in train_unet.py --ildn-split 2019 2023 (2023: a full year the WWLLN
# models never saw). None: the older runs (validation 2022–2023, test Jan–Jun 2024)
ILDN_SPLIT = (2019, 2023)
ILDN_EXTRA_RUNS = {'U-Net, trained on ILDN': '{base}_ildn{split}_{season}_predictions.nc',      # --target ildn
                   'U-Net, fine-tuned on ILDN': '{base}_ildnft{split}_{season}_predictions.nc'}  # … --finetune


def ildn_split_tag():
    return f'_v{ILDN_SPLIT[0]}t{ILDN_SPLIT[1]}' if ILDN_SPLIT else ''


def ildn_test_years(c):
    """the years the ILDN comparison is scored on"""
    return [ILDN_SPLIT[1]] if ILDN_SPLIT else list(c['te_years'])
LAND_LSM     = 0.5                       # land: lsm ≥ 0.5, sea: lsm < 0.5

# Okabe–Ito colours; one per model in every figure
COL = {'Observed': '#000000', 'ILDN': '#000000', 'WWLLN': '#E69F00',
       'U-Net': '#D55E00', 'U-Net (raw)': '#F0A27A', 'CAPE × P': '#0072B2', 'Climatology': '#8C8C8C',
       'Persistence': '#56B4E9', 'Per-cell model': '#009E73',
       '1 window': '#D55E00', '3 windows': '#CC79A7', 'Control': '#8C8C8C'}

# F3 — ablation steps (label, predictions file in the data folder, variable, earlier run folder)
ABLATION = [
    ('Jones et al. (2026) set-up',            'ablation_1_jones_setup_{season}_predictions.nc', 'pred_count_raw', 'unet_12h_mse_jonesnorm_raw_866fb6'),
    ('+ eight inputs of this study',           'ablation_2_our_inputs_{season}_predictions.nc',  'pred_count_raw', 'unet_12h_mse_jonesnorm_raw_f7c7a9'),
    ('+ log-transformed inputs',       'ablation_3_log_inputs_{season}_predictions.nc',  'pred_count_raw', 'unet_12h_mse_jonesnorm_raw_3a89cb'),
    ('+ quantile-mapping calibration', 'ablation_3_log_inputs_{season}_predictions.nc',  'pred_count',     'unet_12h_mse_jonesnorm_cal_112405'),
    ('+ Poisson loss (final model)',   None,                                        'pred_count',     'unet_12h_poisson_cal_6124ab'),
]   # None = the main predictions file. The run folders (earlier Oct–Dec runs) are used for Oct–Dec only.

# F13 — storm history (glob patterns in the data folder; several files = several random seeds)
#   '1 window'  : the normal model (inputs of the current window only)
#   '3 windows' : inputs of the current window + the two previous windows (24 channels, oldest first)
#   'Control'   : the same 3-window model, but the two earlier slots hold inputs from random other days —
#                 same number of inputs, no storm history. If '3 windows' beats 'Control', the gain comes
#                 from the history and not just from a bigger model.
LAG_RUNS = {
    '1 window':  ['{main}', 'unet_12h_poisson_seed*_{season}_predictions.nc'],
    '3 windows': ['unet_12h_poisson_lags3_{season}_predictions.nc', 'unet_12h_poisson_lags3_seed*_{season}_predictions.nc'],
    'Control':   ['unet_12h_poisson_lags3ctrl*_{season}_predictions.nc'],
}
LAG_CKPT = 'unet_12h_poisson{stag}_lags3_best.pt'     # + .json passport with "n_lags" (oldest slot first)

PERCELL_FILE = 'percell_poisson_{season}_predictions.nc'                 # O1
# LightGBM (train_lightgbm.py), scored next to the U-Net when its files exist; {intag} = the run's input set, e.g.
# '_inoursburqir' (from --pred). In T3 and every item that uses c['M'].
LGBM_FILES = {'LightGBM (cell)': 'lgbm_12h_poisson{intag}_cell_{season}_predictions.nc',
              'LightGBM (cell + neighbourhood)': 'lgbm_12h_poisson{intag}_neigh_{season}_predictions.nc'}
LEARNING_CURVE_FILES = {2: 'unet_12h_poisson_train2y_{season}_predictions.nc',
                        4: 'unet_12h_poisson_train4y_{season}_predictions.nc',
                        6: 'unet_12h_poisson_train6y_{season}_predictions.nc',
                        'all': '{main}'}                             # O2 ('all' = every training year)

NICE = {'precipitation': 'Precipitation (IMERG)', 'total_totals_index': 'Total Totals index',
        'ciwc500': 'Cloud ice at 500 hPa', 'total_column_cloud_ice_water': 'Total column cloud ice',
        'cape': 'CAPE', 'k_index': 'K index', 'total_column_cloud_liquid_water': 'Total column cloud liquid',
        'lsm': 'Land–sea mask', 'rh': 'Relative humidity', 'shear': 'Wind shear', 't2m': '2-m temperature',
        'wcd': 'Warm cloud depth', 'relative_humidity': 'Relative humidity',
        'total_column_water_vapour': 'Total column water vapour',
        'cp': 'Convective precipitation (ERA5)', 'mu_li': 'Most-unstable lifted index',
        'mu_mixr': 'Most-unstable mixing ratio', 'rh_500_850': 'Mean RH 850–500 hPa',
        'tb_mean': 'Cloud-top temperature, mean', 'tb_min': 'Cloud-top temperature, coldest',
        'cold_frac': 'Share of cloud tops < 235 K',
        'aod_total': 'Aerosol optical depth, total', 'aod_dust': 'Aerosol optical depth, dust',
        'aod_seasalt': 'Aerosol optical depth, sea salt', 'aod_sulfate': 'Aerosol optical depth, sulfate'}
SOURCE = {   # T1: dataset, units, native resolution
    'precipitation': ('IMERG (NASA GPM)', 'mm h⁻¹', '0.1°, 30 min'),
    'total_totals_index': ('ERA5', 'K', '0.25°, 1 h'),
    'ciwc500': ('ERA5', 'kg kg⁻¹', '0.25°, 1 h'),
    'total_column_cloud_ice_water': ('ERA5', 'kg m⁻²', '0.25°, 1 h'),
    'cape': ('ERA5', 'J kg⁻¹', '0.25°, 1 h'),
    'k_index': ('ERA5', 'K', '0.25°, 1 h'),
    'total_column_cloud_liquid_water': ('ERA5', 'kg m⁻²', '0.25°, 1 h'),
    'lsm': ('ERA5', '0–1', '0.25°'),
    'cp': ('ERA5', 'mm h⁻¹', '0.25°, 1 h'),
    'mu_li': ('from ERA5 (T, q on 16 levels)', 'K', '0.25°, 1 h'),
    'mu_mixr': ('from ERA5 (T, q on 16 levels)', 'g kg⁻¹', '0.25°, 1 h'),
    'rh_500_850': ('from ERA5', '%', '0.25°, 1 h'),
    'tb_mean': ('GPM_MERGIR (infrared)', 'K', '4 km, one image per hour'),
    'tb_min': ('GPM_MERGIR (infrared)', 'K', '4 km, one image per hour'),
    'cold_frac': ('GPM_MERGIR (infrared)', '0–1', '4 km, one image per hour'),
    **{v: ('MERRA-2 (aerosol)', '–', '0.5° × 0.625°, 1 h') for v in ('aod_total', 'aod_dust', 'aod_seasalt', 'aod_sulfate')},
}

# figure sizes (inches): AGU/AMS single column ≈ 3.5, full width ≈ 7.2
W1, W2 = 3.5, 7.2
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 300, 'figure.dpi': 100,
    'axes.grid': False, 'legend.frameon': False,
})
LTG_CMAP = plt.cm.YlGnBu.copy(); LTG_CMAP.set_bad('white'); LTG_CMAP.set_under('white')

CASE_CMAP = plt.cm.magma_r.copy(); CASE_CMAP.set_bad('white'); CASE_CMAP.set_under('white')


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Small helpers
# ═════════════════════════════════════════════════════════════════════════════════════════════
def read_train_config(path, overrides=None):
    """Top-level settings of train_unet.py (plain values and f-strings), read without running it.
    `overrides` replaces settings the way train_unet.py's command-line options do (e.g. ACTIVE_MONTHS)."""
    overrides = overrides or {}
    if not os.path.exists(path):
        return {}
    src = open(path).read()
    cfg, tree = {}, ast.parse(src)
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for tgt in node.targets:
            pairs = [(tgt, node.value)] if isinstance(tgt, ast.Name) else (
                list(zip(tgt.elts, node.value.elts)) if isinstance(tgt, ast.Tuple) and isinstance(node.value, ast.Tuple) else [])
            for t, v in pairs:
                if not isinstance(t, ast.Name):
                    continue
                if t.id in overrides:
                    cfg[t.id] = overrides[t.id]
                    continue
                try:
                    cfg[t.id] = ast.literal_eval(v)
                except Exception:
                    try:
                        cfg[t.id] = eval(compile(ast.Expression(v), path, 'eval'), {'__builtins__': {}}, dict(cfg))
                    except Exception:
                        pass
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SimpleCNN'), None)
    cfg['_model_src'] = ast.get_source_segment(src, cls) if cls else None
    return cfg


def _load(v):
    if not isinstance(v, str):
        return v.item() if hasattr(v, 'item') else v
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(v)
        except Exception:
            pass
    return v


SEASON_MONTHS = {'OND': [10, 11, 12], 'ALL': list(range(1, 13))}
MET_SEASONS = [('DJF', (12, 1, 2)), ('MAM', (3, 4, 5)), ('JJA', (6, 7, 8)), ('SON', (9, 10, 11))]


def season_name(months):
    """Same rule as SEASON in train_unet.py: 'OND', 'ALL', else e.g. 'M060708'."""
    ms = sorted(set(months))
    return next((k for k, v in SEASON_MONTHS.items() if v == ms), 'M' + ''.join(f'{m:02d}' for m in ms))


def months_label(months):
    """'Oct–Dec', 'Jan–Dec', 'Jun', 'Jan, Mar' …"""
    ms = sorted(set(months))
    ab = lambda m: pd.Timestamp(2000, m, 1).strftime('%b')
    if len(ms) == 1:
        return ab(ms[0])
    return f'{ab(ms[0])}–{ab(ms[-1])}' if ms == list(range(ms[0], ms[-1] + 1)) else ', '.join(map(ab, ms))


def whole_year():
    return sorted(MONTHS) == list(range(1, 13))


def rate_note():
    """Unit note for strokes km⁻² yr⁻¹: a season's rate, or nothing for the whole year."""
    return '' if whole_year() else f' ({months_label(MONTHS)} rate)'


def period_groups(months):
    """(label, mask) for 'by month' panels: each month, or each season (DJF …) when there are more than 4."""
    months = np.asarray(months)
    present = sorted(set(months.tolist()))
    if len(present) <= 4:
        return [(pd.Timestamp(2000, m, 1).strftime('%b'), months == m) for m in present]
    return [(lab, np.isin(months, ms)) for lab, ms in MET_SEASONS if np.isin(months, ms).any()]


class Missing(Exception):
    """An input of an item does not exist (yet): the item is skipped, not failed."""


CAPTIONS, NUMBERS, MADE = {}, {}, []
VAL_MODE = False          # --val: graphs on the validation years (development); the test year stays unseen
VAL_ITEMS = ['F4', 'F5', 'F6', 'F7', 'F9', 'F10', 'A1', 'A3', 'A8', 'T3', 'T4']   # default set for --val


def out(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def save(fig, name, caption=None):
    if VAL_MODE and caption:
        caption = ("[VALIDATION years — development only] " + caption.replace('test years', 'validation years')
                   .replace('test year', 'validation year'))
    fig.savefig(out(name + '.pdf'), bbox_inches='tight')
    fig.savefig(out(name + '.png'), bbox_inches='tight', dpi=200)
    plt.close(fig)
    MADE.append(name)
    if caption:
        CAPTIONS[name] = caption
    print(f"  saved {name}.pdf / .png", flush=True)


def letter(ax, s):
    """Panel letter just above the top-left corner (offset in points, so it never hits the tick labels)."""
    ax.annotate(f'({s})', xy=(0, 1), xycoords='axes fraction', xytext=(-4, 5), textcoords='offset points',
                fontsize=9, fontweight='bold', va='bottom', ha='right')


def fmt(x, nd=2):
    return '–' if x is None or not np.isfinite(x) else f'{x:.{nd}f}'


def fmt_ci(m, lo, hi, nd=2):
    return f"{fmt(m, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


TEX = [('\\', r'\textbackslash{}'), ('%', r'\%'), ('&', r'\&'), ('_', r'\_'), ('#', r'\#'),
       ('×', r'$\times$'), ('≥', r'$\geq$'), ('≤', r'$\leq$'), ('−', r'$-$'), ('λ', r'$\lambda$'),
       ('±', r'$\pm$'), ('⁻¹', r'$^{-1}$'), ('⁻²', r'$^{-2}$'), ('²', r'$^{2}$'), ('°', r'\textdegree{}'),
       ('₀', r'$_0$')]


def tex(v):
    s = str(v)
    for a, b in TEX:
        s = s.replace(a, b)
    return s


def write_table(name, df, caption, latex_cols=None, col_format=None):
    if VAL_MODE and caption:
        caption = ("[VALIDATION years — development only] " + caption.replace('test years', 'validation years')
                   .replace('test year', 'validation year'))
    """df → tables/<name>.csv and a LaTeX table tables/<name>.tex (\\input{} it in the thesis)."""
    tdir = out('tables'); os.makedirs(tdir, exist_ok=True)
    df.to_csv(os.path.join(tdir, name + '.csv'), index=False)
    cols = latex_cols or list(df.columns)
    col_format = col_format or ('l' + 'c' * (len(cols) - 1))
    wide = len(cols) > 4                     # scaled to the text width
    lines = [r'% made by thesis_figures.py — \input{tables/' + name + '} in the thesis',
             r'\providecommand{\toprule}{\hline}\providecommand{\midrule}{\hline}\providecommand{\bottomrule}{\hline}'
             r'  % \usepackage{booktabs} gives nicer lines',
             r'\begin{table}[ht]', r'\centering', r'\small', rf'\caption{{{tex(caption)}}}', rf'\label{{tab:{name}}}',
             (r'\resizebox{\textwidth}{!}{' if wide else '') + rf'\begin{{tabular}}{{{col_format}}}', r'\toprule',
             ' & '.join(tex(c) for c in cols) + r' \\', r'\midrule']
    for _, row in df.iterrows():
        lines.append(' & '.join(tex(v) for v in row.values) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}' + ('}' if wide else ''), r'\end{table}']
    with open(os.path.join(tdir, name + '.tex'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    MADE.append(name)
    CAPTIONS[name] = caption
    print(f"  saved tables/{name}.tex / .csv", flush=True)



# ── tables drawn as pictures, in the style of the AGU journals (JGR: Atmospheres) ──
TABLE_BG = '#F3F6FA'          # pale blue-grey panel
TABLE_FONT = 'STIXGeneral'    # a Times-like serif that comes with matplotlib
TABLE_FS = 9                  # font size (pt)


def table_figure(name, columns, rows, align, title=None, subtitle=None, note=None, footnotes=(), width=W2,
                 head_align=None, spread=True):
    r"""A table as a picture (PNG + PDF in tables/): pale panel, serif text, a rule under the title, a thin rule
    under the column headings and a heavy rule under the last row, then the note — like Table 1 of
    Jones et al. (2026). columns: headings ('\n' for two lines); rows: lists of strings (mathtext allowed, '' =
    empty cell); align: 'l' or 'c' per column; head_align: the same for the headings (default: first left, the
    others centred); spread: spread the columns over the width (else 0.3 in between them); footnotes: lines
    after the note (start with $^{\mathrm{a}}$ …)."""
    rc = {'font.family': TABLE_FONT, 'mathtext.fontset': 'stix', 'font.size': TABLE_FS}
    with plt.rc_context(rc):
        fs, lh = TABLE_FS, TABLE_FS * 1.32 / 72                 # font size, line height (in)
        row_h = TABLE_FS * 1.85 / 72
        pad, top = 0.11, 0.10
        tmp = plt.figure(figsize=(width, 2)); r = tmp.canvas.get_renderer()

        def wid(t, **k):
            if not t:
                return 0.0
            return tmp.text(0, 0, t, fontsize=fs, **k).get_window_extent(r).width / tmp.dpi

        ncol = len(columns)
        colw = [max([wid(l) for l in str(c).split('\n')] + [wid(l) for row in rows for l in str(row[j]).split('\n')])
                for j, c in enumerate(columns)]
        rh = [row_h + (max(str(v).count('\n') for v in row)) * lh for row in rows]   # '\n' in a cell: more lines
        gap = (width - 2 * pad - sum(colw)) / max(ncol - 1, 1) if spread else 0.3
        if gap < 0.12 or (not spread and sum(colw) + gap * (ncol - 1) > width - 2 * pad):
            raise ValueError(f'table {name}: {width} in is too narrow ({sum(colw) + 2 * pad:.2f} in of text)')
        xs = [pad + sum(colw[:j]) + gap * j for j in range(ncol)]

        def wrap(text, first_indent=0.0, **k):           # greedy wrap to the panel width
            lines, cur, avail = [], '', width - 2 * pad - first_indent
            for word in text.split(' '):
                trial = (cur + ' ' + word).strip()
                if cur and wid(trial, **k) > avail:
                    lines.append(cur); cur, avail = word, width - 2 * pad
                else:
                    cur = trial
            return lines + ([cur] if cur else [])

        note_lead = 'Note.'
        space = fs * 0.28 / 72                                    # a word space (in)
        note_lines = wrap(note, first_indent=wid(note_lead, style='italic') + space) if note else []
        foot_lines = [l for f in footnotes for l in wrap(f)]
        n_head = max(len(str(c).split('\n')) for c in columns)
        plt.close(tmp)
        h = (top + (2 * lh + 0.06 if title else 0) + 0.06 + n_head * lh + 0.07 + 0.04 + sum(rh) + 0.05
             + 0.07 + (len(note_lines) + len(foot_lines)) * lh + 0.10)
        fig = plt.figure(figsize=(width, h), facecolor=TABLE_BG)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, width); ax.set_ylim(h, 0); ax.axis('off')
        T = lambda x, y, t, **k: ax.text(x, y, t, fontsize=fs, color='black', **k)
        rule = lambda y, lw: ax.plot([0, width], [y, y], color='black', lw=lw, solid_capstyle='butt')
        y = top
        if title:
            T(pad, y + lh / 2, title, fontweight='bold', va='center_baseline'); y += lh
            if subtitle:
                T(pad, y + lh / 2, subtitle, style='italic', va='center_baseline')
            y += lh + 0.06
        rule(y, 0.6); y += 0.06
        y_head = y + n_head * lh                                # headings sit on the lowest line
        head_align = head_align or ['l'] + ['c'] * (ncol - 1)
        for j, c in enumerate(columns):                   # one text per line, all on common baselines
            ctr = head_align[j] == 'c'
            lines = str(c).split('\n')
            for i, line in enumerate(lines):
                T(xs[j] + (colw[j] / 2 if ctr else 0), y_head - (len(lines) - i - 0.5) * lh, line,
                  ha='center' if ctr else 'left', va='center_baseline')
        y = y_head + 0.07
        rule(y, 0.35); y += 0.04
        for row, hr in zip(rows, rh):                     # every cell starts on the row's first baseline
            for j, v in enumerate(row):
                xc = xs[j] + colw[j] / 2 if align[j] == 'c' else xs[j]
                for i, line in enumerate(str(v).split('\n') if v else []):
                    T(xc, y + row_h / 2 + i * lh, line, ha='center' if align[j] == 'c' else 'left',
                      va='center_baseline')
            y += hr
        y += 0.05
        rule(y, 1.2); y += 0.07
        for k, line in enumerate(note_lines):
            x0 = pad
            if k == 0:
                T(pad, y + lh / 2, note_lead, style='italic', va='center_baseline')
                x0 = pad + wid_ext(ax, fig, note_lead, fs) + space
            T(x0, y + lh / 2, line, va='center_baseline'); y += lh
        for line in foot_lines:
            T(pad, y + lh / 2, line, va='center_baseline'); y += lh
        tdir = out('tables'); os.makedirs(tdir, exist_ok=True)
        for ext, kw in (('png', {'dpi': 300}), ('pdf', {})):
            fig.savefig(os.path.join(tdir, f'{name}.{ext}'), facecolor=TABLE_BG, **kw)
        plt.close(fig)
    print(f"  saved tables/{name}.png / .pdf (AGU style)", flush=True)



def _docx_runs(par, text, size, **k):
    r"""add text to a python-docx paragraph; '$^{…}$' (mathtext superscripts, also $^{\mathrm{a}}$) become superscripts"""
    from docx.shared import Pt
    for i, part in enumerate(re.split(r'\$\^\{(.+?)\}\$', str(text))):
        if not part:
            continue
        sup = i % 2 == 1
        r = par.add_run(re.sub(r'\\mathrm\{(.+?)\}', r'\1', part) if sup else part)
        r.font.size, r.font.name, r.font.superscript = Pt(size), 'Times New Roman', sup or None
        for a, v in k.items():
            setattr(r.font, a, v)


def table_docx(name, columns, rows, align, widths, title=None, subtitle=None, note=None, footnotes=(),
               head_align=None, size=9, keep_breaks=False):
    """The same table as table_figure, as a Word table (tables/<name>.docx) with the same look: pale panel, Times
    New Roman, the three rules. Copy it into the thesis with Keep Source Formatting. widths: inches per column
    (A4 with 1-in margins has 6.27 in). Needs python-docx (pip install python-docx); skipped without it."""
    try:
        from docx import Document
        from docx.shared import Pt, Inches, Cm
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.enum.table import WD_ALIGN_VERTICAL
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
    except ImportError:
        print(f"  ({name}.docx skipped: pip install python-docx to also get the Word table)", flush=True)
        return
    def put(parent, el, successors):                      # insert in the order the Word schema wants
        nxt = [ch for ch in parent if ch.tag in {qn(f'w:{t}') for t in successors}]
        (nxt[0].addprevious(el) if nxt else parent.append(el))

    TC_AFTER_BORDERS = ['shd', 'noWrap', 'tcMar', 'textDirection', 'tcFitText', 'vAlign', 'hideMark']
    doc = Document()
    for z in doc.settings.element.findall(qn('w:zoom')):
        z.set(qn('w:percent'), '100')
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
    ncol = len(columns)
    t = doc.add_table(rows=0, cols=ncol)
    t.autofit = False
    for j, w in enumerate(widths):                        # the grid, so every program keeps the widths
        t.columns[j].width = Inches(w)
    tblPr = t._tbl.tblPr
    tw = tblPr.find(qn('w:tblW'))
    if tw is None:
        tw = OxmlElement('w:tblW'); put(tblPr, tw, ['jc', 'tblCellSpacing', 'tblInd', 'tblBorders', 'shd',
                                                     'tblLayout', 'tblCellMar', 'tblLook'])
    tw.set(qn('w:w'), str(int(round(sum(widths) * 1440)))); tw.set(qn('w:type'), 'dxa')
    # (t.autofit = False above already fixes the layout: <w:tblLayout w:type="fixed"/>)
    borders = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        e = OxmlElement(f'w:{side}'); e.set(qn('w:val'), 'nil'); borders.append(e)
    put(tblPr, borders, ['shd', 'tblLayout', 'tblCellMar', 'tblLook', 'tblCaption', 'tblDescription'])
    mar = OxmlElement('w:tblCellMar')
    for side, v in (('top', 20), ('left', 70), ('bottom', 20), ('right', 70)):
        e = OxmlElement(f'w:{side}'); e.set(qn('w:w'), str(v)); e.set(qn('w:type'), 'dxa'); mar.append(e)
    put(tblPr, mar, ['tblLook', 'tblCaption', 'tblDescription'])
    AL = {'l': WD_ALIGN_PARAGRAPH.LEFT, 'c': WD_ALIGN_PARAGRAPH.CENTER}

    def style(cell, bottom=None, w=None):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd'); shd.set(qn('w:val'), 'clear'); shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'), TABLE_BG.lstrip('#')); put(tcPr, shd, TC_AFTER_BORDERS[1:])
        if bottom:
            b = OxmlElement('w:tcBorders'); e = OxmlElement('w:bottom')
            e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(bottom)); e.set(qn('w:color'), '000000')
            b.append(e); put(tcPr, b, TC_AFTER_BORDERS)
        if w is not None:
            cell.width = Inches(w)

    def par(cell, first=True, before=2.5, after=2.5, al='l', hang=False):
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        p.alignment = AL[al]
        f = p.paragraph_format
        f.space_before, f.space_after = Pt(before), Pt(after)
        if hang:
            f.left_indent, f.first_line_indent = Inches(0.25), Inches(-0.25)
        return p

    def full_row(bottom=None):
        r = t.add_row()
        for j, cl in enumerate(r.cells):
            cl.width = Inches(widths[j])
        cell = r.cells[0].merge(r.cells[-1])
        style(cell, bottom)
        return cell
    if title:
        cell = full_row(bottom=6)
        _docx_runs(par(cell, before=4, after=0), title, size, bold=True)
        if subtitle:
            _docx_runs(par(cell, first=False, before=0, after=4), subtitle, size, italic=True)
    head_align = head_align or ['l'] + ['c'] * (ncol - 1)
    r = t.add_row()
    for j, h in enumerate(columns):
        cl = r.cells[j]; style(cl, bottom=4, w=widths[j]); cl.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
        p = par(cl, al=head_align[j])
        for k, line in enumerate(str(h).split('\n')):      # keep the heading's own line breaks
            if k:
                p.add_run().add_break()
            _docx_runs(p, line, size)
    for i, row in enumerate(rows):
        r = t.add_row()
        for j, v in enumerate(row):
            cl = r.cells[j]; style(cl, bottom=12 if i == len(rows) - 1 else None, w=widths[j])
            cl.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            if keep_breaks:                              # the cell's own line breaks, no hanging indent
                p = par(cl, al=align[j])
                for k, line in enumerate(str(v).split('\n')):
                    if k:
                        p.add_run().add_break()
                    _docx_runs(p, line, size)
            else:
                _docx_runs(par(cl, al=align[j], hang=align[j] == 'l' and j > 0), re.sub(r'\n\s*', ' ', str(v)), size)
    if note or footnotes:
        cell = full_row()
        if note:
            p = par(cell, before=4, after=1)
            _docx_runs(p, 'Note. ', size, italic=True); _docx_runs(p, note, size)
        for k, fn in enumerate(footnotes):
            _docx_runs(par(cell, first=not note and k == 0, before=0, after=4 if k == len(footnotes) - 1 else 0), fn, size)
    tdir = out('tables'); os.makedirs(tdir, exist_ok=True)
    doc.save(os.path.join(tdir, name + '.docx'))
    print(f"  saved tables/{name}.docx (Word table)", flush=True)


def window_parts(obs, pred, valid=None, thr=THR, w=WIN):
    """per window: FSS numerator and denominator (w × w cells), hits, misses and false alarms (cell by cell);
    windows outside `valid` count zero"""
    ob, pb = obs >= thr, pred >= thr
    of = uniform_filter(ob.astype('float32'), size=(1, w, w), mode='constant')
    pf = uniform_filter(pb.astype('float32'), size=(1, w, w), mode='constant')
    parts = {'num': ((pf - of) ** 2).sum((1, 2)), 'den': (pf ** 2 + of ** 2).sum((1, 2)),
             'h': (ob & pb).sum((1, 2)).astype(float), 'm': (ob & ~pb).sum((1, 2)).astype(float),
             'f': (~ob & pb).sum((1, 2)).astype(float)}
    if valid is not None:
        parts = {k: np.where(valid, v, 0.0) for k, v in parts.items()}
    return parts


def boot_stat(stat, arrays, blocks, n=N_BOOT, seed=0):
    """stat(*sums) of per-window parts summed over all windows, with its 95 % interval from resampling whole
    blocks — for pooled scores (pooled FSS, F1 …): returns value, low, high"""
    ub, inv = np.unique(blocks, return_inverse=True)
    sums = [np.bincount(inv, a, minlength=len(ub)) for a in arrays]
    with np.errstate(invalid='ignore', divide='ignore'):
        point = stat(*[s.sum() for s in sums])
        idx = np.random.default_rng(seed).integers(0, len(ub), (n, len(ub)))
        b = stat(*[s[idx].sum(1) for s in sums])
    return float(point), *np.nanpercentile(b, [2.5, 97.5])


POOLED_FSS = lambda num, den: 1 - num / den
F1_SCORE = lambda h, m, f: 2 * h / (2 * h + m + f)


def run_info(D):
    """which model the predictions file comes from (printed by T3, so the scores can be checked)"""
    A = D.A or {}
    hp = A.get('hyperparams') if isinstance(A.get('hyperparams'), dict) else {}
    tr = A.get('training') if isinstance(A.get('training'), dict) else {}
    md = A.get('model') if isinstance(A.get('model'), dict) else {}
    when = pd.Timestamp(os.path.getmtime(D.pred_path), unit='s').strftime('%Y-%m-%d %H:%M') if D.pred_path else '?'
    info = {'file': os.path.basename(D.pred_path or '?'), 'written': when,
            'inputs': len(A.get('features') or []), 'seed': hp.get('seed'), 'parameters': md.get('n_params'),
            'train_years': A.get('train_years'), 'val_years': A.get('val_years'), 'test_years': A.get('test_years'),
            'best_epoch': tr.get('best_epoch'), 'epochs_run': tr.get('epochs_run'), 'target': A.get('target', 'wwlln')}
    NUMBERS['run'] = info
    return ("  model of these scores: " + info['file'] + f" (written {when})\n"
            f"    {info['inputs']} inputs, seed {info['seed']}, {info['parameters']} parameters, target {info['target']}, "
            f"best epoch {info['best_epoch']} of {info['epochs_run']}\n"
            f"    training {info['train_years']}, validation {info['val_years']}, test {info['test_years']}")

def wid_ext(ax, fig, text, fs, **k):
    """width (in) of a text in an existing figure (used for the italic 'Note.' lead)"""
    t = ax.text(0, 0, text, fontsize=fs, style='italic', **k)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w

def block_ids(times):
    t = pd.DatetimeIndex(times)
    start = pd.to_datetime([f'{y}-{m:02d}-01' for y, m in zip(t.year, np.full(len(t), MONTHS[0]))])
    return np.asarray(t.year * 1000 + ((t - start).days // BLOCK_DAYS))


def boot_ci(vals, blocks, n=N_BOOT, seed=0):
    """95 % CI of the mean of `vals` (NaNs ignored) by resampling whole blocks."""
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return np.nan, np.nan
    ub, inv = np.unique(np.asarray(blocks)[ok], return_inverse=True)
    s, c = np.bincount(inv, v[ok]), np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(ub), (n, len(ub)))
    b = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def paired_ci(a, b, blocks):
    """Mean of a − b (per-window scores of two models on the same windows) with its 95 % block-bootstrap CI."""
    return mean_ci(np.asarray(a, float) - np.asarray(b, float), blocks)


def mean_ci(vals, blocks, seed=0):
    v = np.asarray(vals, float)
    lo, hi = boot_ci(v, blocks, seed=seed)
    return (np.nanmean(v) if np.isfinite(v).any() else np.nan), lo, hi


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Scores
# ═════════════════════════════════════════════════════════════════════════════════════════════
def fss_series(obs, pred, thr=THR, w=WIN, hi=None, valid=None):
    """FSS of every window (NaN where neither field has an event). `hi` turns the threshold into a bin."""
    ob = obs >= thr if hi is None else (obs >= thr) & (obs < hi)
    pb = pred >= thr if hi is None else (pred >= thr) & (pred < hi)
    of = uniform_filter(ob.astype('float32'), size=(1, w, w), mode='constant')
    pf = uniform_filter(pb.astype('float32'), size=(1, w, w), mode='constant')
    num = ((pf - of) ** 2).sum((1, 2)); den = (pf ** 2 + of ** 2).sum((1, 2))
    res = np.full(len(obs), np.nan)
    ok = den > 0
    res[ok] = 1 - num[ok] / den[ok]
    if valid is not None:
        res[~valid] = np.nan
    return res


def categorical(obs, pred, thr=THR, valid=None):
    if valid is not None:
        obs, pred = obs[valid], pred[valid]
    o, p = (obs >= thr).ravel(), (pred >= thr).ravel()
    h, m, f = np.sum(o & p), np.sum(o & ~p), np.sum(~o & p)
    pod = h / max(h + m, 1); sr = h / max(h + f, 1)
    return {'POD': pod, 'SR': sr, 'CSI': h / max(h + m + f, 1), 'F1': 2 * pod * sr / max(pod + sr, 1e-12),
            'freq_bias': (h + f) / max(h + m, 1), 'event_rate': p.mean()}


def fit_quantile_map(pred, obs):
    probs = np.unique(np.concatenate([np.linspace(0, 0.9, 200), 1 - np.logspace(-6, -1, 2000)]))
    qp = np.quantile(np.nan_to_num(pred).ravel(), probs)
    qo = np.quantile(np.nan_to_num(obs).ravel(), probs)
    return np.maximum.accumulate(qp) + np.arange(len(qp)) * 1e-12, qo


def calibrate(pred_val, obs_val, pred):
    qp, qo = fit_quantile_map(pred_val, obs_val)
    return np.interp(pred, qp, qo).reshape(pred.shape)


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Data (loaded once, only when an item needs it)
# ═════════════════════════════════════════════════════════════════════════════════════════════
class Data:
    def __init__(self, args):
        self.args = args
        months = getattr(args, 'months', None)
        self.cfg = read_train_config(args.train_script, {'ACTIVE_MONTHS': sorted(set(months))} if months else None)
        m = re.search(r'_(OND|ALL|M\d+)_predictions\.nc$', args.pred or '')
        if m and m.group(1) in SEASON_MONTHS and m.group(1) != self.cfg.get('SEASON', 'OND'):
            # --pred of another season: read the settings of that season (aggregated file, checkpoint …)
            self.cfg = read_train_config(args.train_script, {'ACTIVE_MONTHS': SEASON_MONTHS[m.group(1)]})
        self.season = m.group(1) if m else (self.cfg.get('SEASON') or 'OND')
        self.stag = '' if self.season == 'OND' else '_' + self.season
        self.eval_months = sorted(set(getattr(args, 'eval_months', None) or [])) or None
        self.data_dir = args.data_dir or self.cfg.get('DATA_DIR') or os.path.join(HERE, 'data')
        rel = lambda p: os.path.join(self.data_dir, os.path.basename(p)) if p else None
        tag = self.cfg.get('RUN_TAG') or ''
        if tag:      # a variant (--lags, --seed …) set in the file itself: figures are still about the main run
            print(f"NOTE: train_unet.py has RUN_TAG '{tag}' — using the main run's files (without '{tag}')", flush=True)
            for k in ('OUT_PATH', 'CKPT_PATH'):
                if self.cfg.get(k):
                    self.cfg[k] = (self.cfg[k].replace(f'{tag}_{self.season}_', f'_{self.season}_')
                                   .replace(tag + '_best', '_best'))
        self.pred_path = args.pred if args.pred and os.path.isabs(args.pred) else (
            os.path.join(self.data_dir, args.pred) if args.pred else rel(self.cfg.get('OUT_PATH')))
        if getattr(args, 'val', False) and self.pred_path:        # the validation-year predictions of that run
            self.pred_path = re.sub(r'_predictions\.nc$', '_predictions_val.nc', self.pred_path)
        self.prep_path = rel(self.cfg.get('PREP_PATH'))
        self.hourly_path = rel(self.cfg.get('DATA_PATH'))
        self.ckpt_path = rel(self.cfg.get('CKPT_PATH'))
        self._cache = {}

    def path(self, name):
        if name is None or name == '{main}':
            return self.pred_path
        name = name.replace('{season}', self.season).replace('{stag}', self.stag)
        return name if os.path.isabs(name) else os.path.join(self.data_dir, name)

    @property
    def period_word(self):
        return "year" if whole_year() else "season"

    # ── predictions of the final model ──
    def pred(self):
        if 'pred' not in self._cache:
            if not self.pred_path or not os.path.exists(self.pred_path):
                raise Missing(f"predictions file {self.pred_path} (run train_unet.py first)")
            p = xr.open_dataset(self.pred_path).load()
            self.A = {k: _load(v) for k, v in p.attrs.items()}
            self.agg = int(self.A.get('agg_hours', 12))
            global MONTHS
            # MONTHS = the months that are scored (test months; older files: the training months)
            MONTHS = list(self.A.get('test_months') or self.A.get('months', [10, 11, 12]))
            self.train_months = list(self.A.get('months', [10, 11, 12]))
            if self.eval_months:                     # score on some months only (e.g. Oct–Dec of a whole-year model)
                em = [m for m in MONTHS if m in self.eval_months]
                if not em:
                    raise Missing(f'test windows in months {self.eval_months} (the model has months {MONTHS})')
                p = p.sel(time=p.time.dt.month.isin(em))
                print(f"  scoring on {months_label(em)} only: {p.sizes['time']} test windows "
                      f"(model trained on {months_label(MONTHS)})", flush=True)
                MONTHS = em
            self._cache['pred'] = p
        return self._cache['pred']

    # ── aggregated data file (inputs + WWLLN on the model grid, all years) ──
    def prep(self):
        if 'prep' not in self._cache:
            p = self.pred()
            # the aggregated file of the run's own input set (e.g. jones_israel_12h_ALL_inoursburqir.nc), so the
            # baselines (climatology, persistence, CAPE × P) use exactly the model's windows; else the default file
            path = run_inputs_path(self) or self.prep_path
            if not path or not os.path.exists(path):
                raise Missing(f"aggregated data file {path} (train_unet.py builds it)")
            print(f"  data file (inputs, WWLLN, baselines): {os.path.basename(path)}", flush=True)
            ds = xr.open_dataset(path)
            ds = ds.sel(lat=p.lat.values, lon=p.lon.values, method='nearest').load()
            ds = ds.assign_coords(lat=p.lat.values, lon=p.lon.values)
            self._cache['prep'] = ds
        return self._cache['prep']

    # ── everything derived: split, observations, baselines ──
    def core(self):
        if 'core' in self._cache:
            return self._cache['core']
        p, ds = self.pred(), self.prep()
        A = self.A
        years = pd.DatetimeIndex(ds.time.values).year
        tr_years = A.get('train_years') or []
        va_years = A.get('val_years') or []
        te_times = p.time.values
        idx_tr = np.where(np.isin(years, tr_years))[0]
        idx_va = np.where(np.isin(years, va_years))[0]
        t_index = {t: i for i, t in enumerate(ds.time.values)}
        idx_te = np.array([t_index[t] for t in te_times])
        ltg = np.nan_to_num(ds['ltg'].values.astype('float32'))
        mon = pd.DatetimeIndex(ds.time.values).month
        obs_te, obs_va = np.nan_to_num(p['obs_count'].values.astype('float32')), ltg[idx_va]
        c = {'times': te_times, 'blocks': block_ids(te_times), 'months': pd.DatetimeIndex(te_times).month,
             'obs': obs_te, 'obs_val': obs_va, 'idx_tr': idx_tr, 'idx_va': idx_va, 'idx_te': idx_te,
             'tr_years': tr_years, 'va_years': va_years, 'te_years': sorted(set(pd.DatetimeIndex(te_times).year)),
             'lats': p.lat.values, 'lons': p.lon.values}
        lsm = ds['lsm'] if 'lsm' in ds else None
        c['lsm'] = None if lsm is None else (lsm.isel(time=0) if 'time' in lsm.dims else lsm).values
        # models on the test windows (strokes per window); 'cal' = quantile-mapped on the validation year
        M, M_val = {}, {}
        M['U-Net'] = np.nan_to_num(p['pred_count'].values.astype('float32'))
        if 'pred_count_raw' in p:
            M['U-Net (raw)'] = np.nan_to_num(p['pred_count_raw'].values.astype('float32'))
        # training-year mean per month (a month without training windows gets the all-month mean)
        clim = {m: ltg[idx_tr][mon[idx_tr] == m].mean(0) if (mon[idx_tr] == m).any() else ltg[idx_tr].mean(0)
                for m in sorted(set(mon))}
        clim_va = np.stack([clim[m] for m in mon[idx_va]]); clim_te = np.stack([clim[m] for m in mon[idx_te]])
        M['Climatology'] = calibrate(clim_va, obs_va, clim_te)
        RAW = {'U-Net': M.get('U-Net (raw)', M['U-Net']), 'Climatology': clim_te}
        if 'cape' in ds and 'precipitation' in ds:
            cp = (np.nan_to_num(ds['cape'].values).clip(min=0) * np.nan_to_num(ds['precipitation'].values).clip(min=0))
            c_r14 = ltg[idx_tr].sum() / max(cp[idx_tr].sum(), 1e-12)
            RAW['CAPE × P'] = (c_r14 * cp[idx_te]).astype('float32')
            M['CAPE × P'] = calibrate(c_r14 * cp[idx_va], obs_va, RAW['CAPE × P'])
            c['r14_c'] = float(c_r14)
            c['r14_rate'] = RAW['CAPE × P']
            c['r14_rate_val'] = (c_r14 * cp[idx_va]).astype('float32')
        prev = np.full_like(obs_te, np.nan)
        step = np.timedelta64(self.agg, 'h')
        for j, i in enumerate(idx_te):
            k = t_index.get(ds.time.values[i] - step)
            if k is not None:
                prev[j] = ltg[k]
        c['valid_pers'] = np.isfinite(prev).all(axis=(1, 2))
        M['Persistence'] = np.nan_to_num(prev)
        if os.path.exists(self.path(PERCELL_FILE)):
            pc = xr.open_dataset(self.path(PERCELL_FILE)).sel(time=te_times)
            M['Per-cell model'] = np.nan_to_num(pc['pred_count'].values.astype('float32'))
        _intag = re.search(r'_(in(?:ours|burq|ir|aer)+)(?=_)', os.path.basename(self.pred_path or ''))
        for name, pat in LGBM_FILES.items():
            path = self.path(pat.replace('{intag}', '_' + _intag.group(1) if _intag else ''))
            if not os.path.exists(path):
                continue
            with xr.open_dataset(path) as lg:
                if not np.isin(te_times, lg.time.values).all():
                    print(f"  {os.path.basename(path)} does not cover the test windows — '{name}' left out", flush=True)
                    continue
                lg = lg.sel(time=te_times)
                M[name] = np.nan_to_num(lg['pred_count'].values.astype('float32'))
                RAW[name] = np.nan_to_num(lg['pred_count_raw'].values.astype('float32'))
        c['M'], c['RAW'] = M, RAW
        c['clim_by_month'] = clim
        # land / sea, cell area (km²) and the unit conversion strokes/window → strokes km⁻² yr⁻¹
        R = 6371.0
        lats, lons = c['lats'], c['lons']
        dlat, dlon = abs(np.diff(lats).mean()), abs(np.diff(lons).mean())
        area = (R * np.deg2rad(dlat)) * (R * np.deg2rad(dlon) * np.cos(np.deg2rad(lats)))[:, None] * np.ones((1, len(lons)))
        c['area'] = area
        c['to_density'] = lambda m: m * (365.25 * 24 / self.agg) / area
        c['ltg_all'], c['mon_all'], c['ds_times'] = ltg, mon, ds.time.values
        self._cache['core'] = c
        return c

    def valid(self, name, c):
        return c['valid_pers'] if name == 'Persistence' else None


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Maps
# ═════════════════════════════════════════════════════════════════════════════════════════════
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    PROJ = ccrs.PlateCarree()
except Exception:
    PROJ = None
COAST = None      # coastlines from Natural Earth (downloaded once by cartopy); else the land–sea mask contour


def _coast_ok():
    global COAST
    if COAST is None:
        try:
            next(iter(cfeature.COASTLINE.with_scale('50m').geometries()))
            next(iter(cfeature.BORDERS.with_scale('50m').geometries()))
            COAST = True
        except Exception:
            print("  (cartopy could not get coastlines — drawing the land–sea mask outline instead)", flush=True)
            COAST = False
    return COAST


def map_axes(nrows, ncols, width, extra_h=0.0, hspace=0.08, wspace=0.04, extent=None):
    ext = extent
    aspect = (ext[1] - ext[0]) / (ext[3] - ext[2])
    h = width * 0.86 / ncols / aspect * nrows * (1 + hspace) + extra_h
    kw = {'subplot_kw': {'projection': PROJ}} if PROJ is not None else {}
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, h), squeeze=False, **kw)
    fig.subplots_adjust(hspace=hspace, wspace=wspace)
    return fig, axs


def draw_map(ax, c, field, cmap, norm, extent=None, coast=True, ticks=(True, True), lats=None, lons=None):
    lats = c['lats'] if lats is None else lats
    lons = c['lons'] if lons is None else lons
    ext = extent or [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]
    if PROJ is not None:
        im = ax.pcolormesh(lons, lats, field, cmap=cmap, norm=norm, shading='nearest', transform=PROJ, rasterized=True)
        ax.set_extent(ext, crs=PROJ)
        if coast and _coast_ok():
            ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.5, edgecolor='0.2')
            ax.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=0.3, edgecolor='0.5')
        elif coast:
            _lsm_coast(ax, c, lats, lons)
        st = 5 if ext[1] - ext[0] > 12 else 2
        xt = [x for x in range(int(np.ceil(ext[0] / st) * st), int(np.floor(ext[1])) + 1, st)]
        yt = [y for y in range(int(np.ceil(ext[2] / st) * st), int(np.floor(ext[3])) + 1, st)]
        if ticks[0]:
            ax.set_xticks(xt, crs=PROJ); ax.xaxis.set_major_formatter(LongitudeFormatter())
        if ticks[1]:
            ax.set_yticks(yt, crs=PROJ); ax.yaxis.set_major_formatter(LatitudeFormatter())
    else:
        im = ax.pcolormesh(lons, lats, field, cmap=cmap, norm=norm, shading='nearest', rasterized=True)
        if coast:
            _lsm_coast(ax, c, lats, lons)
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect('equal')
        f = mticker.FuncFormatter(lambda v, _: f'{v:g}°')
        ax.xaxis.set_major_formatter(f); ax.yaxis.set_major_formatter(f)
        st = 5 if ext[1] - ext[0] > 12 else 2
        ax.xaxis.set_major_locator(mticker.MultipleLocator(st)); ax.yaxis.set_major_locator(mticker.MultipleLocator(st))
        if not ticks[0]:
            ax.set_xticklabels([])
        if not ticks[1]:
            ax.set_yticklabels([])
    ax.tick_params(labelsize=6.5, length=2)
    return im


def _lsm_coast(ax, c, lats, lons):
    if c.get('lsm') is None:
        return
    li = np.abs(c['lats'][None, :] - np.asarray(lats)[:, None]).argmin(1)     # works for either lat order
    lj = np.abs(c['lons'][None, :] - np.asarray(lons)[:, None]).argmin(1)
    l2 = c['lsm'][np.ix_(li, lj)]
    kw = {'transform': PROJ} if PROJ is not None else {}
    ax.contour(lons, lats, l2, levels=[0.5], colors='0.2', linewidths=0.5, **kw)


def box_outline(ax, box, **kw):
    lat0, lat1, lon0, lon1 = box
    t = {'transform': PROJ} if PROJ is not None else {}
    ax.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], **kw, **t)


def colorbar(fig, im, axs, label, **kw):
    cb = fig.colorbar(im, ax=axs, shrink=kw.pop('shrink', 0.85), pad=kw.pop('pad', 0.02), **kw)
    cb.set_label(label, fontsize=7); cb.ax.tick_params(labelsize=6.5)
    return cb


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Main figures
# ═════════════════════════════════════════════════════════════════════════════════════════════


def _pred_file_fss(D, path, var, c):
    if not os.path.exists(path):
        return None
    f = xr.open_dataset(path)
    if var not in f:
        return None
    f = f.sel(time=c['times'])
    return fss_series(c['obs'], np.nan_to_num(f[var].values))


def _models_for_skill(c):
    return [k for k in ['U-Net', 'Per-cell model', 'CAPE × P', 'Climatology', 'Persistence'] if k in c['M']]


def _cases_figure(D, c, idx, name, caption, row_labels=None, cmap=None, density=False, hist=None):
    """case-study maps: rows = windows idx, columns = WWLLN, U-Net, CAPE × P. Cells below the event threshold
    (THR strokes per cell) are white. density=True: values in strokes km⁻² yr⁻¹ (the window's count as a yearly
    rate, as Figure 1), log scale in whole decades; else strokes per cell per window. cmap: None = CASE_CMAP."""
    cols = [('WWLLN (observed)', c['obs'])] + [(n, c['M'][n]) for n in ['U-Net', 'CAPE × P'] if n in c['M']]
    lats, lons = c['lats'], c['lons']
    ext = [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]
    fig, axs = map_axes(len(idx), len(cols), W2, extra_h=0.3, hspace=0.18, wspace=0.03, extent=ext)
    cm = CASE_CMAP if cmap is None else plt.get_cmap(cmap).copy()
    cm.set_bad('white'); cm.set_under('white')
    conv = c['to_density'] if density else (lambda m: m)
    shown = lambda arr, t: np.where(arr[t] >= THR, conv(arr[t]), np.nan)       # below the threshold: white
    vals = np.concatenate([shown(c['obs'], t).ravel() for t in idx])
    vals = vals[np.isfinite(vals)]
    if density:                                          # whole decades, as Figure 1
        lo = 10.0 ** np.floor(np.log10(vals.min())) if len(vals) else 1.0
        hi = 10.0 ** np.ceil(np.log10(np.percentile(vals, 99))) if len(vals) else 10.0
        norm = mcolors.LogNorm(vmin=lo, vmax=max(hi, lo * 10))
        label = 'strokes km$^{-2}$ yr$^{-1}$'
    else:
        vmax = max(np.percentile(vals, 99) if len(vals) else 10, THR * 2)
        norm = mcolors.LogNorm(vmin=THR, vmax=vmax)
        label = f'strokes per cell per {D.agg} h'
    fss = {n: fss_series(c['obs'], m) for n, m in cols[1:]}
    for r, t in enumerate(idx):
        for j, (n, arr) in enumerate(cols):
            ax = axs[r, j]
            im = draw_map(ax, c, shown(arr, t), cm, norm, ticks=(r == len(idx) - 1, j == 0))
            lab = pd.Timestamp(c['times'][t]).strftime('%d %b %Y %H UTC') if j == 0 else f"FSS {fmt(fss[n][t])}"
            ax.set_title(f"{n}: {lab}" if j else f"WWLLN: {lab}", fontsize=6.8, loc='left', pad=2)
        if row_labels:                                   # e.g. 'High FSS', on the left of each row
            axs[r, 0].text(-0.3, 0.5, row_labels[r], transform=axs[r, 0].transAxes, rotation=90,
                           ha='center', va='center', fontweight='bold', fontsize=8)
    cb = colorbar(fig, im, axs, label, extend='max', shrink=0.7)
    if density:
        cb.set_ticks([10.0 ** k for k in range(int(np.log10(norm.vmin)), int(np.log10(norm.vmax)) + 1)])
    if hist is not None:                                 # a histogram under the maps: where the cases sit
        fig.canvas.draw()                                # (map positions are final only after drawing)
        p0, p1 = axs[-1, 0].get_position(), axs[-1, -1].get_position()
        H = fig.get_size_inches()[1]
        hx = fig.add_axes([p0.x0, p0.y0 - 1.55 / H, p1.x1 - p0.x0, 1.0 / H])
        hx.hist(hist['values'], bins=hist.get('bins', np.arange(0, 1.0001, 0.05)), color='0.78', edgecolor='white',
                lw=0.6)
        if hist.get('zero'):                             # e.g. a difference of two scores: 0 = equal
            hx.axvline(0, color='0.3', lw=1.1)
        for k, (v, lab) in enumerate(hist['marks']):
            hx.axvline(v, color='black', ls='--', lw=0.9)
            hx.text(v, 1.03 + 0.13 * (k % 2), lab, transform=hx.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=6.8)
        hx.set_xlim(*hist.get('xlim', (0, 1)))
        hx.set_xlabel(hist['xlabel'], fontsize=7.5); hx.set_ylabel('Number of windows', fontsize=7.5)
        hx.tick_params(labelsize=7)
        for sp in ('top', 'right'):
            hx.spines[sp].set_visible(False)
    save(fig, name, caption)


# ── model-based items (F11, F13c, O3) ────────────────────────────────────────────────────────
def run_inputs_path(D):
    """the aggregated file of the run's input set, e.g. jones_israel_12h_ALL_inoursburqir.nc (D.prep() reads the
    file of the default input set in train_unet.py, which lacks Burq's and the cloud-top inputs); None if absent"""
    m = re.search(r'_(in(?:ours|burq|ir|aer)+)(?=_)', os.path.basename(D.pred_path or ''))
    if not m or not D.prep_path:
        return None
    path = re.sub(r'(_in(?:ours|burq|ir|aer)+)?\.nc$', f'_{m.group(1)}.nc', D.prep_path)
    return path if os.path.exists(path) else None


class ModelCtx:
    """Rebuilds the model inputs exactly as train_unet.py does and loads a checkpoint.
    The checkpoint and the input file are those of the run in --pred (its run tag, e.g. '_inoursburqir'), not the
    defaults of train_unet.py. Inputs are read and standardised only for the windows asked for (memory)."""
    def __init__(self, D, ckpt_path=None, n_lags=1):
        try:
            import torch, torch.nn as nn
        except ImportError:
            raise Missing('PyTorch (run this item where train_unet.py runs)')
        self.torch = torch
        cfg, c = D.cfg, D.core()
        if cfg.get('_model_src') is None:
            raise Missing(f'SimpleCNN class in {D.args.train_script}')
        tag = D.A.get('run_tag') if isinstance(D.A.get('run_tag'), str) else None
        auto = (os.path.join(D.data_dir, f"unet_{D.agg}h_{D.A.get('loss') or 'poisson'}{D.stag}{tag}_best.pt")
                if tag is not None else None)
        ckpt = ckpt_path or (auto if auto and os.path.exists(auto) else D.ckpt_path)
        if not ckpt or not os.path.exists(ckpt):
            raise Missing(f'checkpoint {ckpt}')
        if (D.A.get('loss') or 'poisson') != 'poisson':
            raise Missing('a Poisson model (this item reads the model output as a Poisson rate)')
        if D.A.get('hourly_inputs'):
            raise Missing('a run with window-mean inputs (this item rebuilds 12-h mean inputs; not for --hourly runs)')
        ns = {'nn': nn, 'torch': torch}
        exec(cfg['_model_src'], ns)
        feats = list(D.A.get('features') or cfg['feature_name'])
        logf = list(D.A.get('log_features') or cfg.get('LOG_FEATURES', []))
        ds, src_name = D.prep(), os.path.basename(D.prep_path or '?')
        if not set(feats) <= set(ds.data_vars):          # the run used inputs the default file does not have
            path = run_inputs_path(D)
            if path is None:
                raise Missing(f'the aggregated file with the inputs {sorted(set(feats) - set(ds.data_vars))}')
            ds = xr.open_dataset(path)
            ds = ds.sel(lat=c['lats'], lon=c['lons'], method='nearest').assign_coords(lat=c['lats'], lon=c['lons'])
            src_name = os.path.basename(path)
        print(f"    model: {os.path.basename(ckpt)}, inputs from {src_name}", flush=True)
        self.ds, self.feats, self.logf, self.n_lags, self.c = ds, feats, logf, n_lags, c
        self.t_index = {t: i for i, t in enumerate(ds.time.values)}
        self.step = np.timedelta64(D.agg, 'h')
        self.norm_all = D.A.get('norm', 'month') == 'all'
        # standardisation as train_unet.py: mean and std of the TRAINING windows, after log(1 + x); one input at a time
        tr = np.array(sorted(self.t_index[t] for t in c['ds_times'][c['idx_tr']] if t in self.t_index))
        mon_tr = pd.DatetimeIndex(ds.time.values[tr]).month
        self.stats = {}
        for v in feats:
            x = self._raw(v, tr).astype('float64')
            if self.norm_all:                            # one mean/std per input (train_unet.py NORM = 'all')
                self.stats[v] = {0: (np.nanmean(x), np.nanstd(x))}
            else:                                        # per calendar month (older runs); other months: overall
                self.stats[v] = {m: (np.nanmean(x[mon_tr == m]), np.nanstd(x[mon_tr == m])) for m in np.unique(mon_tr)}
                self.stats[v][0] = (np.nanmean(x), np.nanstd(x))
        self.model = ns['SimpleCNN'](len(feats) * n_lags, len(c['lats']), len(c['lons']))
        self.model.load_state_dict(torch.load(ckpt, map_location='cpu'))
        self.model.eval()

    def _raw(self, v, pos):
        da = self.ds[v]
        x = (da.isel(time=pos).values if 'time' in da.dims          # a constant field (lsm) may have no time axis
             else np.broadcast_to(da.values, (len(pos),) + da.shape)).astype('float32')
        return np.log1p(np.clip(x, 0, None)) if v in self.logf else x

    def _z(self, pos):
        """standardised inputs (len(pos), F, y, x) of the windows at positions pos of the input file"""
        mon = pd.DatetimeIndex(self.ds.time.values[pos]).month
        out = np.empty((len(pos), len(self.feats)) + (len(self.c['lats']), len(self.c['lons'])), dtype='float32')
        for k, v in enumerate(self.feats):
            x, st = self._raw(v, pos), self.stats[v]
            if self.norm_all:
                z = (x - st[0][0]) / st[0][1]
            else:
                mu = np.array([st.get(m, st[0])[0] for m in mon])[:, None, None]
                sd = np.array([st.get(m, st[0])[1] for m in mon])[:, None, None]
                z = (x - mu) / sd
            out[:, k] = np.nan_to_num(z)                # missing values → 0 (the training mean), as train_unet.py
        return out

    def inputs(self, idx):
        """(n, F·n_lags, y, x); slots ordered oldest → newest. Windows without history are dropped.
        idx: positions in D.prep() (c['idx_tr'], c['idx_va'], c['idx_te'])."""
        times = self.c['ds_times']
        keep, src = [], []
        for i in idx:
            s = [self.t_index.get(times[i] - k * self.step) for k in range(self.n_lags - 1, -1, -1)]
            if any(x is None for x in s):
                continue
            keep.append(i); src.append(s)
        if not keep:
            raise Missing('model inputs for the requested windows')
        uniq, inv = np.unique(np.array(src).ravel(), return_inverse=True)
        Zu = self._z(uniq)
        X = Zu[inv].reshape((len(keep), self.n_lags * len(self.feats)) + Zu.shape[2:])
        return np.array(keep, dtype=int), X

    def rate(self, X, bs=32):
        torch = self.torch
        with torch.no_grad():
            out = [self.model(torch.from_numpy(X[i:i + bs])).numpy()[:, 0] for i in range(0, len(X), bs)]
        return np.exp(np.clip(np.concatenate(out), -20, 12))


def _ildn(D):
    if 'ildn' in D._cache:
        return D._cache['ildn']
    files = {int(re.search(r'_(\d{4})\.nc$', f).group(1)): f
             for f in sorted(glob.glob(os.path.join(D.data_dir, ILDN_GLOB)))}
    if not files:
        raise Missing(f'ILDN files {ILDN_GLOB} in {D.data_dir} (python process_ildn.py)')
    c = D.core()
    p = D.pred()
    uvar = 'pred_count_raw' if 'pred_count_raw' in p else 'pred_count'     # expected strokes (Poisson rate)
    parts = [p[[uvar, 'obs_count']]]
    ex = re.sub(r'_predictions\.nc$', '_predictions_extra.nc', D.pred_path)
    if os.path.exists(ex):
        parts.append(xr.open_dataset(ex)[[uvar, 'obs_count']].load())
    pr = xr.concat(parts, dim='time').sortby('time')
    years = sorted(set(files) & set(pd.DatetimeIndex(pr.time.values).year))
    if not years:
        raise Missing('a year with both ILDN data and model predictions')
    lats, lons = c['lats'], c['lons']
    win, hourly = [], []
    for y in years:
        with xr.open_dataset(files[y]) as f:
            cnt = f['lightning_count'].astype('float32').load()
            av = f['data_available'].astype('float32').load()
        rs = f'{D.agg}h'
        win.append(cnt.resample(time=rs).sum().where(av.resample(time=rs).sum() == D.agg))   # whole windows only
        hb = cnt.isel(lat=np.where((cnt.lat >= ILDN_BOX[0] - 1e-6) & (cnt.lat <= ILDN_BOX[1] + 1e-6))[0],
                      lon=np.where((cnt.lon >= ILDN_BOX[2] - 1e-6) & (cnt.lon <= ILDN_BOX[3] + 1e-6))[0])
        hourly.append(hb.sum(['lat', 'lon']).where(av == 1).to_series())
    ilw = (xr.concat(win, dim='time').reindex(time=pr.time.values)
           .reindex(lat=lats, lon=lons, method='nearest', tolerance=0.01).transpose('time', 'lat', 'lon').values)
    _bi = np.where((lats >= ILDN_BOX[0]) & (lats <= ILDN_BOX[1]))[0]
    _bj = np.where((lons >= ILDN_BOX[2]) & (lons <= ILDN_BOX[3]))[0]
    cov = (np.isfinite(ilw[:, _bi][:, :, _bj]).all(axis=(1, 2))
           & np.isin(pd.DatetimeIndex(pr.time.values).month, MONTHS))           # windows ILDN covers
    pr = pr.isel(time=np.where(cov)[0])
    I_full = np.nan_to_num(ilw[cov]).astype('float32')
    times = pd.DatetimeIndex(pr.time.values)
    years = sorted(set(times.year))
    covered = set(zip(times.year, times.month))
    bi = np.where((lats >= ILDN_BOX[0]) & (lats <= ILDN_BOX[1]))[0]
    bj = np.where((lons >= ILDN_BOX[2]) & (lons <= ILDN_BOX[3]))[0]
    crop = lambda a: a[:, bi][:, :, bj]
    fields = {'U-Net': crop(np.nan_to_num(pr[uvar].values)), 'WWLLN': crop(np.nan_to_num(pr['obs_count'].values))}
    ds = D.prep()
    ti = {t: i for i, t in enumerate(ds.time.values)}
    ii = np.array([ti[t] for t in pr.time.values])
    if 'r14_c' in c:
        cp = np.nan_to_num(ds['cape'].values[ii]).clip(min=0) * np.nan_to_num(ds['precipitation'].values[ii]).clip(min=0)
        fields['CAPE × P'] = crop(c['r14_c'] * cp)
    mon = pd.DatetimeIndex(ds.time.values).month
    fields['Climatology'] = crop(np.stack([c['clim_by_month'][m] for m in mon[ii]]))
    I = crop(I_full)
    _m = re.match(r'(.+)_(OND|ALL|M\d+)_predictions\.nc$', os.path.basename(D.pred_path or ''))
    fields_cal = {}                                  # the extra runs' own calibrated predictions (pred_count)
    base_cal = {}                                    # the baselines train_unet.py calibrated like those runs
    run_attrs = {}
    for name, pat in (ILDN_EXTRA_RUNS.items() if _m else []):
        path = os.path.join(os.path.dirname(D.pred_path),
                            pat.format(base=_m.group(1), season=_m.group(2), split=ildn_split_tag()))
        if not os.path.exists(path):
            print(f"  ILDN: {os.path.basename(path)} not found — '{name}' left out", flush=True)
            continue
        with xr.open_dataset(path) as x:
            # was the fine-tuned run started from THIS WWLLN model? (the checkpoints' .json passports say)
            base_ft, main_t = '', str((getattr(D, 'A', None) or {}).get('ckpt_trained_at', ''))
            try:
                _A = getattr(D, 'A', None) or {}
                _tag, _loss = _A.get('run_tag', ''), _A.get('loss') or 'poisson'
                _j = os.path.join(D.data_dir, f"unet_{D.agg}h_{_loss}{D.stag}{x.attrs.get('run_tag', _tag + '_ildnft')}"
                                              "_best.pt.json")
                base_ft = str(json.load(open(_j)).get('finetuned_from') or '')
            except Exception:
                pass
            if 'fine-tuned' in name and base_ft and main_t and base_ft not in ('None', '') and base_ft != main_t:
                print(f"  ILDN: WARNING — {name} was fine-tuned from the WWLLN model trained at {base_ft}, but the "
                      f"predictions file is from the model trained at {main_t}: fine-tune it again "
                      "(train_unet.py --target ildn --finetune) so both start from the same model", flush=True)
            v = 'pred_count_raw' if 'pred_count_raw' in x else 'pred_count'     # expected strokes, as the U-Net
            a = (x[v].reindex(time=pr.time.values).reindex(lat=lats, lon=lons, method='nearest', tolerance=0.01)
                 .transpose('time', 'lat', 'lon').values.astype('float32'))
            run_attrs[name] = dict(x.attrs)
            for bn, vn in (('U-Net', 'base_wwlln_unet'), ('CAPE × P', 'base_cape_p')):
                if vn in x and bn not in base_cal:
                    base_cal[bn] = crop(x[vn].reindex(time=pr.time.values)
                                        .reindex(lat=lats, lon=lons, method='nearest', tolerance=0.01)
                                        .transpose('time', 'lat', 'lon').values.astype('float32'))
            if 'pred_count' in x:                    # calibrated in train_unet.py (ILDN: on ILDN_VAL_YEARS)
                fields_cal[name] = crop(x['pred_count'].reindex(time=pr.time.values)
                                        .reindex(lat=lats, lon=lons, method='nearest', tolerance=0.01)
                                        .transpose('time', 'lat', 'lon').values.astype('float32'))
        fields[name] = crop(a)                       # NaN in the windows the run has no prediction for
        print(f"  ILDN: {name} from {os.path.basename(path)} "
              f"({int(np.isfinite(fields[name]).all(axis=(1, 2)).sum())} windows)", flush=True)

    def fss_mean(ob, eb):
        s = fss_series(ob.astype('float32'), eb.astype('float32'), thr=0.5)
        return float(np.nanmean(s)) if np.isfinite(s).any() else np.nan

    def scores(Io, est, t):
        from sklearn.metrics import roc_auc_score
        ok = np.isfinite(est).all(axis=(1, 2))           # the windows this run has predictions for
        if ok.sum() < 3:
            return {}
        Io, est, t = Io[ok], est[ok], t[ok]
        ti_, te_ = Io.sum((1, 2)), est.sum((1, 2))
        act = ti_ >= 1
        ob = Io >= 1
        f0 = ob.mean()
        thr = np.quantile(est, 1 - f0) if 0 < f0 < 1 else np.inf
        efm = est >= thr if thr > 0 else est > 0
        s1 = fss_series((Io >= 1).astype('float32'), (est >= 1).astype('float32'), thr=0.5)
        return {'n_windows': int(ok.sum()), 'fss_ge1_ci': [float(x) for x in mean_ci(s1, block_ids(t))],
                'spearman_box_total': float(spearmanr(te_, ti_)[0]),
                'auc_active_window': float(roc_auc_score(act, te_)) if 0 < act.sum() < len(act) else np.nan,
                'fss_freq_matched': fss_mean(ob, efm), 'fss_ge1': fss_mean(ob, est >= 1),
                'map_spearman': float(spearmanr(est.mean(0).ravel(), Io.mean(0).ravel())[0]),
                'ratio_to_ildn': float(te_.sum() / max(ti_.sum(), 1e-9))}
    groups = {str(y): times.year == y for y in years}
    groups['all'] = np.ones(len(times), bool)
    every = np.all([np.isfinite(f).all(axis=(1, 2)) for f in fields.values()], axis=0)
    if not every.all():                                  # e.g. a run with test-year predictions only
        groups['common'] = every                         # the windows every run covers: a fair comparison
    res = {g: {n: scores(I[m], f[m], times[m]) for n, f in fields.items()} for g, m in groups.items()}
    for g, m in groups.items():
        res[g]['_ildn'] = {'strokes_in_box': int(I[m].sum()), 'windows': int(m.sum())}
    per_year = {y: sorted({m for (yy, m) in covered if yy == y}) for y in years}
    period = '; '.join(f"{months_label(ms)} {y}" for y, ms in per_year.items() if ms)
    print(f"  ILDN comparison: {period}", flush=True)
    _cm = groups.get('common', groups['all'])
    _cy = sorted(set(times[_cm].year))
    _cper = '; '.join(f"{months_label(sorted({m for (yy, m) in covered if yy == y and m in set(times[_cm & (times.year == y)].month)}))} {y}"
                      for y in _cy)
    D._cache['ildn'] = {'I': I, 'fields': fields, 'fields_cal': fields_cal, 'base_cal': base_cal,
                        'run_attrs': run_attrs, 'times': times, 'years': years,
                        'scores': res, 'bi': bi, 'bj': bj,
                        'common': _cm, 'period_common': _cper,
                        'blat': lats[bi], 'blon': lons[bj], 'il_hourly': pd.concat(hourly), 'period': period}
    return D._cache['ildn']


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Tables
# ═════════════════════════════════════════════════════════════════════════════════════════════


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Appendix
# ═════════════════════════════════════════════════════════════════════════════════════════════


# ═════════════════════════════════════════════════════════════════════════════════════════════
# Optional analyses
# ═════════════════════════════════════════════════════════════════════════════════════════════


# ═════════════════════════════════════════════════════════════════════════════════════════════
MONTHS = [10, 11, 12]

# every name, also the _private helpers, for `from thesis_figures.common import *` in the figure files
__all__ = [n for n in dir() if not n.startswith('__')]
