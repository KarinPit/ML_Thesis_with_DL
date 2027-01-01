"""
python -m thesis_figures — make every thesis figure and table (or some: --only F1 F4 T3; list them: --list).
Each item is its own file in this folder (see __init__.py); this file only runs them and writes captions.md
and thesis_numbers.json.
"""
import importlib, os, sys
if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403
import thesis_figures.common as C

MODULES = {
    'F1': 'f01_lightning_climatology',
    'F2': 'f02_pipeline',
    'F2B': 'f02b_input_levels',
    'F3': 'f03_ablation',
    'F4': 'f04_fss_vs_scale',
    'F5': 'f05_bias_maps',
    'F6': 'f06_cell_scatter_land_sea',
    'F7': 'f07_skill_by_intensity',
    'F8': 'f08_reliability',
    'F9': 'f09_season_timeseries',
    'F10': 'f10_case_studies',
    'F11': 'f11_importance',
    'F12': 'f12_ildn',
    'F13': 'f13_storm_history',
    'F14': 'f14_scores_bars',
    'F15': 'f15_seeds',
    'F16': 'f16_roc_pr',
    'F17': 'f17_ildn_skill',
    'F18': 'f18_ildn_map',
    'F19': 'f19_ildn_cases',
    'F20': 'f20_ildn_roc_pr',
    'F21': 'f21_unet_scales',
    'F22': 'f22_ildn_unet_scales',
    'T1': 't1_data_sources',
    'T2': 't2_model_training',
    'T3': 't3_scores',
    'T4': 't4_bias_land_sea',
    'T5': 't5_ildn_scores',
    'T6': 't6_ildn_table3',
    'T7': 't7_data_splits',
    'A1': 'a1_monthly_maps',
    'A2': 'a2_input_correlations',
    'A3': 'a3_all_pixels',
    'A4': 'a4_training_curves',
    'A5': 'a5_robustness',
    'A6': 'a6_more_cases',
    'A7': 'a7_ildn_time_alignment',
    'A8': 'a8_fss_by_month',
    'O2': 'o2_learning_curve',
    'O3': 'o3_receptive_field',
    'O4': 'o4_day_night',
    'P2': 'p2_figure2_pieces',     # pieces for the hand-made Figure 2 (only with --only P2)
    'P3': 'p3_lightgbm_fss',       # paper: FSS of the LightGBM models through the test year (only with --only P3)
}


class _Items(dict):
    """item → its make() function, imported from the item's file on first use"""
    def __missing__(self, k):
        if k not in MODULES:
            raise KeyError(k)
        self[k] = importlib.import_module(f'thesis_figures.{MODULES[k]}').make
        return self[k]

    def __contains__(self, k):
        return k in MODULES

    def __iter__(self):
        return iter(MODULES)

    def items(self):
        return [(k, self[k]) for k in MODULES]


ITEMS = _Items()


def main(only=None):
    ap = argparse.ArgumentParser(description='All thesis figures and tables.')
    ap.add_argument('--only', nargs='*', help='items to make, e.g. F4 F5 T3 (default: all)')
    ap.add_argument('--list', action='store_true', help='list the items and stop')
    ap.add_argument('--pred', help='predictions file (default: OUT_PATH of train_unet.py)')
    ap.add_argument('--data-dir', help='data folder (default: DATA_DIR of train_unet.py)')
    ap.add_argument('--train-script', default=TRAIN_SCRIPT)
    ap.add_argument('--train-log', help='printed output of train_unet.py, for A4')
    ap.add_argument('--audit-log', help='printed output of audit.py, for A5')
    ap.add_argument('--hourly-corr', action='store_true', help='A2: also correlate the other hourly variables (slow)')
    ap.add_argument('--months', type=int, nargs='+',
                    help='which run: its months, like train_unet.py --months (default: ACTIVE_MONTHS in train_unet.py)')
    ap.add_argument('--val', action='store_true',
                    help='graphs on the VALIDATION years (2021, 2022) instead of the test year, for developing the '
                         'model; output folder ends in _val. Default items: ' + ' '.join(VAL_ITEMS))
    ap.add_argument('--eval-months', type=int, nargs='+',
                    help='score on these months only, e.g. 10 11 12 (whole-year model on Oct–Dec)')
    ap.add_argument('--out', help=f'output folder (default {C.OUT_DIR}, + _<season> other than Oct–Dec, '
                                  f'+ _eval<months> with --eval-months)')
    args = ap.parse_args()
    if only:                            # python -m thesis_figures.<item file>
        args.only = list(only)
    if args.list:
        for k, f in ITEMS.items():
            print(f"  {k:4s} {f.__name__}")
        return
    D = Data(args)
    C.VAL_MODE = bool(args.val)
    if args.out:
        C.OUT_DIR = args.out
    elif D.season != 'OND' or D.eval_months or C.VAL_MODE:
        C.OUT_DIR = C.OUT_DIR + ('' if D.season == 'OND' else f'_{D.season}') + (
            f'_eval{season_name(D.eval_months)}' if D.eval_months else '') + ('_val' if C.VAL_MODE else '')
    if not args.out and args.pred:
        # a variant run (e.g. --pred unet_12h_poisson_inburq_ALL_predictions.nc): its own folder, so the main
        # run's figures are not overwritten
        m = re.match(r'unet_\d+h_(?:poisson|mse|log_mse)(?:_jonesnorm)?(_.+?)_(?:OND|ALL|M\d+)_predictions',
                     os.path.basename(args.pred))
        if m:
            C.OUT_DIR = C.OUT_DIR.replace(os.path.join('figures', 'thesis'), os.path.join('figures', 'thesis' + m.group(1)), 1)
    if C.VAL_MODE and not os.path.exists(D.pred_path or ''):
        sys.exit(f"{D.pred_path} not found — run train_unet.py once more (with the same options): it now also "
                 f"saves the validation-year predictions. No retraining needed.")
    todo = [k.upper() for k in args.only] if args.only else (VAL_ITEMS if C.VAL_MODE else [k for k in ITEMS if not k.startswith('P')])
    unknown = [k for k in todo if k not in ITEMS]
    if unknown:
        sys.exit(f"unknown items {unknown}; use --list")
    print(f"predictions: {D.pred_path}\ndata folder: {D.data_dir}\noutput:      {C.OUT_DIR}\n"
          f"season:      {D.season}" + (f", scored on months {D.eval_months}" if D.eval_months else ''), flush=True)
    status = {}
    for k in todo:
        print(f"\n{k} — {ITEMS[k].__name__}", flush=True)
        try:
            ITEMS[k](D)
            status[k] = 'made'
        except Missing as e:
            status[k] = f'skipped: needs {e}'
            print(f"  skipped — needs {e}", flush=True)
        except Exception as e:
            status[k] = f'FAILED: {type(e).__name__}: {e}'
            traceback.print_exc()
    os.makedirs(C.OUT_DIR, exist_ok=True)
    caps, nums, order = {}, {}, []
    if args.only:            # keep the captions and numbers of the items not made this time
        if os.path.exists(out('captions.md')):
            for part in open(out('captions.md')).read().split('\n## ')[1:]:
                name, _, text = part.partition('\n\n')
                caps[name.strip()] = text.strip()
                order.append(name.strip())
        if os.path.exists(out('thesis_numbers.json')):
            try:
                nums = json.load(open(out('thesis_numbers.json')))
            except Exception:
                nums = {}
    for name in MADE:
        caps[name] = CAPTIONS.get(name, '')
        if name not in order:
            order.append(name)
    nums.update(NUMBERS)
    with open(out('captions.md'), 'w') as fh:
        fh.write('# Draft captions\n\nGenerated by python -m thesis_figures from '
                 f'{os.path.basename(D.pred_path or "?")}. Numbers are from this run; edit the wording freely.\n\n')
        for name in order:
            fh.write(f"## {name}\n\n{caps[name]}\n\n")
    with open(out('thesis_numbers.json'), 'w') as fh:
        json.dump(nums, fh, indent=1, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else str(x))
    print('\n' + '=' * 70)
    for k, s in status.items():
        print(f"  {k:4s} {s}")
    print(f"\n  figures, tables/, captions.md, thesis_numbers.json → {C.OUT_DIR}")
    if any(s.startswith('FAILED') for s in status.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
