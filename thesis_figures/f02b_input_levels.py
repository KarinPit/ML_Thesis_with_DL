"""
Figure 2b: which part of the air column each input describes (schematic)

Left: a thunderstorm drawn on a pressure axis. Right: one lane per input, grouped into
whole column · variable depth · fixed levels and layers · surface · cloud top.
Needs no data; if a predictions file is given, only the inputs of that run are shown.

Run just this item (on EC2 or anywhere, from the repo folder):
    python -m thesis_figures.f02b_input_levels [--pred FILE]
"""
import math, os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f02b_input_levels.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

# ── settings for this figure ────────────────────────────────────────────────────────────────
F2B_SIZE = (W2, 4.3)                    # inches (AGU full width)
P_TICKS = [1000, 850, 700, 500, 300, 200, 100]   # hPa on the left axis
P_LINES = [850, 700, 500]               # dashed reference levels across the figure
Z_TOP = 16.2                            # top of the drawn column (km) ≈ 100 hPa
MU_DEPTH = 300                          # hPa above the surface searched for the most-unstable parcel
# group headers; every bar has the same style and colour
GROUPS = {'col': 'Whole\ncolumn', 'var': 'Variable\ndepth', 'fix': 'Fixed levels\nand layers', 'sfc': 'Surface',
          'top': 'Cloud\ntop'}
BAR_COL = '#3b6e9e'                     # one colour for every bar
BAR_HW = 0.16                           # half width of a bar (lanes are 1 apart)
THIN = 0.4                              # height (km) of the bar for a single level
# lanes: (group, variables of the lane, label)
LANES = [
    ('col', ['total_column_cloud_ice_water'], 'Column cloud ice'),
    ('col', ['total_column_cloud_liquid_water'], 'Column cloud liquid'),
    ('var', ['cape'], 'CAPE'),
    ('fix', ['ciwc500'], 'Cloud ice at 500 hPa'),
    ('fix', ['k_index'], 'K index'),
    ('fix', ['total_totals_index'], 'Total Totals'),
    ('fix', ['rh_500_850'], 'RH 850–500 hPa'),
    ('fix', ['mu_li'], 'MU lifted index'),
    ('fix', ['mu_mixr'], 'MU mixing ratio'),
    ('sfc', ['precipitation'], 'Precipitation (IMERG)'),
    ('sfc', ['cp'], 'Convective precip. (ERA5)'),
    ('sfc', ['lsm'], 'Land–sea mask'),
    ('top', ['tb_mean', 'tb_min', 'cold_frac'], 'Cloud-top T$_b$ (3 fields)'),
]
# the drawn storm (km): cloud base, cloud top, LFC and EL of the CAPE lane, MU parcel start
Z_BASE, Z_CTOP, Z_LFC, Z_EL, Z_MU = 1.5, 12.3, 1.9, 11.9, 0.8
CLOUD_TIERS = [   # (circles (x, z, r) in km, shade, body) drawn top to bottom
    ([(4.6, 10.2, 0.9), (4.0, 9.6, 0.8), (5.2, 9.7, 0.85), (4.6, 9.0, 1.0)], '#9ba5b0', '#c1c8d0'),
    ([(3.8, 7.8, 1.1), (5.3, 7.9, 1.1), (4.5, 7.1, 1.25), (3.3, 6.7, 0.8), (5.9, 6.8, 0.85)], '#87929e', '#aab3bd'),
    ([(3.2, 5.2, 1.1), (4.5, 5.0, 1.4), (5.8, 5.1, 1.2), (2.4, 4.4, 0.8), (6.7, 4.5, 0.85)], '#747f8c', '#949ea9'),
    ([(2.0, 2.9, 0.95), (3.2, 3.1, 1.25), (4.6, 3.2, 1.45), (6.0, 3.0, 1.3), (7.2, 2.7, 0.95), (1.3, 2.2, 0.6),
      (7.9, 2.2, 0.65)], '#606b78', '#7d8895'),
]
ANVIL = [(1.0, 11.55), (1.15, 12.15), (1.6, 12.3), (8.3, 12.35), (8.85, 12.1), (8.7, 11.75), (6.4, 11.45),
         (5.5, 11.1), (5.1, 10.4), (4.1, 10.4), (3.7, 11.1), (2.8, 11.4)]
GROUND, BOLT, BOLT_LIGHT, RAIN, REF = '#9cc995', '#ffc22e', '#ffe47a', '#b4c2d1', '#c4c4c4'


def z_of_p(p):
    """height (km) of pressure p (hPa) in the standard atmosphere"""
    return 44.3308 * (1 - (p / 1013.25) ** 0.190263)


def _ribbon(line, widths):
    L, R = [], []
    for i, (x, y) in enumerate(line):
        segs = ([(x - line[i - 1][0], y - line[i - 1][1])] if i else []) + \
               ([(line[i + 1][0] - x, line[i + 1][1] - y)] if i < len(line) - 1 else [])
        ns = [(-dy / math.hypot(dx, dy), dx / math.hypot(dx, dy)) for dx, dy in segs]
        mx, my = sum(n[0] for n in ns), sum(n[1] for n in ns)
        m = math.hypot(mx, my); mx, my = mx / m, my / m
        h = widths[i] / 2 * min(1 / max(mx * ns[0][0] + my * ns[0][1], 1e-3), 2.2)
        L.append((x + mx * h, y + my * h)); R.append((x - mx * h, y - my * h))
    return L + R[::-1]


def _storm(ax):
    """flat thunderstorm, ground, rain, lightning and an infrared satellite, in km"""
    P = lambda pts, **k: ax.add_patch(mpatches.Polygon(pts, closed=True, lw=0, **k))
    ax.add_patch(mpatches.Rectangle((-1, -1.2), 20, 1.2, fc=GROUND, lw=0, zorder=1))
    rng = np.random.default_rng(3)
    for x in np.arange(1.6, 7.9, 0.42):                      # rain
        z = Z_BASE - rng.uniform(0.15, 0.45)
        while z > 0.25:
            ax.plot([x, x - 0.12], [z, z - 0.32], color=RAIN, lw=1.1, solid_capstyle='round', zorder=2)
            z -= rng.uniform(0.6, 0.85)
    for line, w in [([(3.1, 1.5), (2.75, 1.05), (3.2, 0.95), (2.7, 0.45), (3.05, 0.38), (2.6, -0.05)],
                     [0.42, 0.38, 0.38, 0.3, 0.26, 0.03]),
                    ([(6.1, 1.5), (6.4, 1.1), (6.0, 1.0), (6.45, 0.55), (6.2, 0.5), (6.55, 0.1)],
                     [0.34, 0.3, 0.3, 0.24, 0.2, 0.03])]:
        P(_ribbon(line, w), fc=BOLT, zorder=3)
        P(_ribbon(line, [v * 0.38 for v in w]), fc=BOLT_LIGHT, zorder=3)
    P(ANVIL, fc='#a9b2bc', zorder=4)                          # anvil: shade, then the lighter body
    P([(x - 0.05, z + 0.07) for x, z in ANVIL], fc='#cbd2d9', zorder=4)
    ax.add_patch(mpatches.Circle((4.6, 12.25), 0.45, fc='#cbd2d9', lw=0, zorder=3.9))   # overshooting top
    for k, (cs, shade, body) in enumerate(CLOUD_TIERS):
        zo = 5 + k
        for x, z, r in cs:
            ax.add_patch(mpatches.Circle((x, z), r, fc=shade, lw=0, zorder=zo))
        if k == len(CLOUD_TIERS) - 1:                           # fill between the lowest lobes, rounded ends
            ax.add_patch(mpatches.FancyBboxPatch((0.95, Z_BASE), 7.6, 1.35, boxstyle='round,pad=0,rounding_size=0.5',
                                                 fc=shade, lw=0, zorder=zo))
        for x, z, r in cs:
            ax.add_patch(mpatches.Circle((x - 0.07 * r, z + 0.08 * r), 0.88 * r, fc=body, lw=0, zorder=zo))
        if k == len(CLOUD_TIERS) - 1:
            ax.add_patch(mpatches.FancyBboxPatch((1.0, Z_BASE + 0.3), 7.45, 1.0, boxstyle='round,pad=0,rounding_size=0.45',
                                                 fc=body, lw=0, zorder=zo))
            ax.add_patch(mpatches.FancyBboxPatch((0.95, Z_BASE), 7.6, 0.3, boxstyle='round,pad=0,rounding_size=0.15',
                                                 fc='#4d5764', lw=0, zorder=zo + 0.6))  # dark flat base
    # satellite looking down at the cloud top
    sx, sz = 7.6, 15.4
    ax.add_patch(mpatches.Rectangle((sx - 0.28, sz - 0.2), 0.56, 0.4, fc='#4d5764', lw=0, zorder=6))
    for d in (-1, 1):
        ax.plot([sx + d * 0.28, sx + d * 0.5], [sz, sz], color='#4d5764', lw=0.8, zorder=6)
        ax.add_patch(mpatches.Rectangle((sx + d * 0.5 - (0.9 if d < 0 else 0), sz - 0.17), 0.9, 0.34,
                                        fc='#7f9fbf', ec='#4d5764', lw=0.5, zorder=6))
    ax.annotate('', xy=(6.9, Z_CTOP + 0.15), xytext=(sx - 0.15, sz - 0.3),
                arrowprops=dict(arrowstyle='-|>', color='0.35', lw=0.8, ls=(0, (2.5, 2)), mutation_scale=7))
    ax.text(sx, sz + 0.45, 'IR satellite', ha='center', va='bottom', fontsize=6.5, color='0.3')


def F2b_input_levels(D):
    feats = None
    try:
        D.pred(); feats = list(D.A.get('features') or []) or None
    except Missing:
        pass
    lanes = [L for L in LANES if feats is None or any(v in feats for v in L[1])]
    groups = [g for g in GROUPS if any(L[0] == g for L in lanes)]
    xs = [float(i) for i in range(len(lanes))]                 # lane positions: the same gap everywhere

    fig = plt.figure(figsize=F2B_SIZE)
    W, H = F2B_SIZE
    ax_c = fig.add_axes([0.085, 0.25, 0.195, 0.62])            # storm
    ax_l = fig.add_axes([0.305, 0.25, 0.625, 0.62])            # lanes (same heights, own tick labels)
    ylim = (-0.9, 17.2)
    cw_in, ch_in = 0.195 * W, 0.62 * H                         # equal km units in the storm panel
    ax_c.set_xlim(0, (ylim[1] - ylim[0]) * cw_in / ch_in); ax_c.set_ylim(*ylim)
    _storm(ax_c)
    # pressure axis (left) and height axis (right)
    ax_c.set_yticks([z_of_p(p) for p in P_TICKS]); ax_c.set_yticklabels([str(p) for p in P_TICKS])
    ax_c.set_ylabel('Pressure (hPa)')
    ax_c.set_xticks([])
    for s in ('top', 'right', 'bottom'):
        ax_c.spines[s].set_visible(False)
    ax_l.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    for s in ('top', 'left', 'bottom'):
        ax_l.spines[s].set_visible(False)
    ax_l.spines['right'].set_visible(True)
    ax_l.tick_params(axis='y', which='both', left=False, labelleft=False, right=True, labelright=True)
    ax_l.yaxis.set_label_position('right')
    ax_l.set_yticks(range(0, 17, 2)); ax_l.set_yticklabels([str(v) for v in range(0, 17, 2)])
    ax_l.set_ylabel('Height (km, standard atmosphere)')
    ax_l.set_xticks(xs); ax_l.set_xticklabels([L[2] for L in lanes], rotation=45, ha='right',
                                              rotation_mode='anchor', fontsize=7)
    ax_l.tick_params(axis='x', length=0, pad=4)
    for ax in (ax_c, ax_l):                                    # reference levels and the ground
        for p in P_LINES:
            ax.axhline(z_of_p(p), color=REF, lw=0.6, ls=(0, (4, 3)), zorder=0.5)
        ax.axhline(0, color='0.35', lw=0.8, zorder=0.6)
    ax_l.axhspan(ylim[0], 0, color=GROUND, alpha=0.35, lw=0, zorder=0.4)
    for xl in xs:                                              # faint lane guides
        ax_l.plot([xl, xl], [0, Z_TOP], color='0.9', lw=0.6, zorder=0.7)

    # each input: bars over the heights it uses, all in one style; a single level is a thin bar
    z850, z700, z500 = z_of_p(850), z_of_p(700), z_of_p(500)
    z_mu = z_of_p(1013.25 - MU_DEPTH)
    lvl = lambda z: (z - THIN / 2, z + THIN / 2)
    SEG = {'total_column_cloud_ice_water': [(0, ylim[1])], 'total_column_cloud_liquid_water': [(0, ylim[1])],
           'cape': [(Z_LFC, Z_EL)], 'ciwc500': [lvl(z500)], 'k_index': [lvl(z850), lvl(z700), lvl(z500)],
           'total_totals_index': [lvl(z850), lvl(z500)], 'rh_500_850': [(z850, z500)],
           'mu_li': [(0, z_mu), lvl(z500)], 'mu_mixr': [(0, z_mu)],
           'precipitation': [(0, THIN)], 'cp': [(0, THIN)], 'lsm': [(0, THIN)], 'tb_mean': [lvl(Z_CTOP)]}
    small = dict(fontsize=6, color='0.3')
    for (g, vs, lab), xl in zip(lanes, xs):
        for z0, z1 in SEG[vs[0]]:
            ax_l.add_patch(mpatches.Rectangle((xl - BAR_HW, z0), 2 * BAR_HW, z1 - z0, fc=BAR_COL, lw=0, zorder=3))
        if vs[0] == 'cape':
            ax_l.text(xl + BAR_HW + 0.12, Z_LFC + 0.1, 'LFC', va='center', **small)
            ax_l.text(xl + BAR_HW + 0.12, Z_EL - 0.1, 'EL', va='center', **small)
    # group headers with a rule
    for g in groups:
        gx = [xl for (gg, *_), xl in zip(lanes, xs) if gg == g]
        ax_l.plot([gx[0] - 0.3, gx[-1] + 0.3], [ylim[1] + 0.35] * 2, color='0.35', lw=1.0,
                  solid_capstyle='butt', clip_on=False)
        ax_l.text((gx[0] + gx[-1]) / 2, ylim[1] + 0.65, GROUPS[g], ha='center', va='bottom', fontsize=6.5,
                  fontweight='bold', color='0.15', clip_on=False, linespacing=1.1)
    ax_c.set_ylim(*ylim); ax_l.set_ylim(*ylim)

    save(fig, 'F02b_input_levels',
         "Which part of the air column each model input describes. Left: a schematic thunderstorm on a pressure "
         "axis (heights from the standard atmosphere); dashed lines mark 850, 700 and 500 hPa. Right: for each "
         "input, bars cover the heights it uses; a thin bar is a single level. Whole column: totals from the "
         "surface to the top of the atmosphere. Variable depth: CAPE sums the buoyancy of a lifted parcel from its "
         "level of free convection (LFC) to its equilibrium level (EL), both set by the weather. Fixed levels and "
         "layers: cloud ice at 500 hPa; K index, T₈₅₀ − T₅₀₀ + Td₈₅₀ − (T₇₀₀ − Td₇₀₀); Total Totals, "
         "T₈₅₀ + Td₈₅₀ − 2 T₅₀₀; mean relative humidity over 850–500 hPa. The most-unstable (MU) parcel is the "
         f"air with the highest equivalent potential temperature in the lowest {MU_DEPTH} hPa above the surface: "
         "the MU mixing ratio is its water vapour, and the MU lifted index lifts it to 500 hPa and compares it "
         "with the air there. Surface: precipitation reaching the ground and the land–sea mask. Cloud top: "
         "infrared brightness temperature of the highest opaque surface, seen from a satellite (GPM_MERGIR); its "
         "height varies with the cloud. Heights in the drawing are illustrative.")

ITEM, make = 'F2B', F2b_input_levels

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
