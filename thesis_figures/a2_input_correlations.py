"""
Appendix A2: correlation of each input with lightning

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a2_input_correlations [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a2_input_correlations.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def A2_correlations(D):
    c = D.core(); ds = D.prep()
    tr = c['idx_tr']
    y = c['ltg_all'][tr].ravel()
    rng = np.random.default_rng(0)
    samp = rng.choice(y.size, size=min(2_000_000, y.size), replace=False)
    feats = [v for v in (D.A.get('features') or []) if v in ds and v != 'lsm']
    res = {}
    for v in feats:
        a = np.nan_to_num(ds[v].values[tr]).ravel()[samp]
        if a.std() > 0:
            res[v] = (pearsonr(a, y[samp])[0], spearmanr(a, y[samp])[0])
    extra = []
    if D.args.hourly_corr and D.hourly_path and os.path.exists(D.hourly_path):
        h = xr.open_dataset(D.hourly_path).sel(lat=c['lats'], lon=c['lons'], method='nearest')
        extra = [v for v in h.data_vars if v not in res and v not in ('ltg', 'lsm') and 'time' in h[v].dims]
        tt = pd.DatetimeIndex(h.time.values)
        sel = np.isin(tt.year, c['tr_years']) & np.isin(tt.month, C.MONTHS)
        lt = h['ltg'].isel(time=np.where(sel)[0]).resample(time=f'{D.agg}h').sum(min_count=1).values.ravel()
        s2 = rng.choice(lt.size, size=min(2_000_000, lt.size), replace=False)
        for v in extra:
            a = h[v].isel(time=np.where(sel)[0]).resample(time=f'{D.agg}h').mean().values.ravel()[s2]
            ok = np.isfinite(a) & np.isfinite(lt[s2])
            if ok.sum() > 100 and np.std(a[ok]) > 0:
                res[v] = (pearsonr(a[ok], lt[s2][ok])[0], spearmanr(a[ok], lt[s2][ok])[0])
    names = sorted(res, key=lambda v: -abs(res[v][1]))
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [res[v][0] for v in names], 0.4, color='#0072B2', label='Pearson')
    ax.bar(x + 0.2, [res[v][1] for v in names], 0.4, color='#E69F00', label='Spearman')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([NICE.get(v, v) + ('' if v in feats else ' *') for v in names], rotation=40, ha='right')
    ax.set_ylabel(f'correlation with strokes per {D.agg} h'); ax.legend()
    save(fig, 'A2_input_correlations',
         f"Correlation of each variable with lightning on the training years ({min(c['tr_years'])}–{max(c['tr_years'])})"
         + (", sorted by |Spearman|. * = tested but not used as input." if extra else ", sorted by |Spearman|."))

ITEM, make = 'A2', A2_correlations

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
