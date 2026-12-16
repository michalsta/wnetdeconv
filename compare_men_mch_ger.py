"""Compare the MEN_MCH_GER grid results with the ground truth.

Reads every result CSV written by run_grid_gt_men_mch_ger.sh under
Results/MEN_MCH_GER and reports, for each configuration (processing,
max_peak_fraction, solver, trash-cost grid), the L1 distance between the
estimated and the true proportions (sum over the three components of
|estimate - truth|; 0 = exact, 2 = disjoint). Estimates are normalised to sum 1
first, as in plot_men_mch_ger_parity.py: deconv constrains only w >= 0, and in
series II and III its proportions sum to as little as 0.26 at small experimental
trash costs. The number of grid points whose raw proportions sum to less than
0.999 is printed.

  - shared: the one (experimental, theoretical) trash-cost pair that minimises
    the mean L1 over the selected mixtures, and the L1 of each mixture there;
  - oracle: the lowest L1 of each mixture over the whole grid;
  - median: the median L1 of each mixture over the whole grid.

Both "shared" and "oracle" choose the trash costs with the ground truth, so they
are optimistic. After the table, the estimates at the shared pair of each
solver's best configuration are printed.

Ground truth (Data/MEN_MCH_GER, see gt_molar.md):
  -gt integrated: mixture_<R>-I_gt_integrated.csv (series I only);
  -gt molar:      mixture_<R>-<S>_gt.csv (nominal molar fractions, all series).
The solvers return fractions of the positive HSQC signal; no conversion to
molar fractions is applied.

Grid points where the trash costs leave no room for transport are dropped. A
mixture unit and a component unit are matched over a distance d only if that is
cheaper than discarding both: d < min(C_exp, C_theo) for deconv and constrained
(unmatched mixture and component mass annihilate at the smaller trash cost), and
d < C_exp + C_theo for magnetstein (independent trash, both sides charged). The
smallest non-zero distance on these grids is one 1H step, 0.0078273 ppm (also with
13C positions divided by 10: one 13C step is then 0.0098). Below that reach only
peaks at exactly the same position can be matched, the rest is discarded, and the
proportions are barely constrained by the data (e.g. deconv at C_exp = C_theo =
0.005 keeps a near-uniform vector summing to 0.69 for R1-III). -min_reach_steps
sets the threshold in 1H steps (default 1; 0 keeps every point). The count of
dropped points is printed.

Grid points where all three proportions are exactly 1/3 are also dropped: there the
objective does not depend on the proportions and the solver returns its start
point (constrained on R1-II and R1-III, trash cost 0.005 on either axis). Their
number is printed. Result files with fewer rows than their grid are reported
and skipped.

Usage:
  python compare_men_mch_ger.py                       # series I vs integrated gt
  python compare_men_mch_ger.py -gt molar -series II
  python compare_men_mch_ger.py -gt molar -series III -proc clipped_thr_5
  python compare_men_mch_ger.py -scale none      # unscaled 13C axis only

The scale column is the position scaling of the run (-scale_nucl of
run_grid_gt.py): 13C=10 (13C positions divided by 10) or none.
"""

import argparse
import re
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

from grid_search import grid_values

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results" / "MEN_MCH_GER"
DATA = ROOT / "Data" / "MEN_MCH_GER"
CROP = "2D_1H(0,140)_13C(0,8)"
COMPONENTS = ["geraniol", "menthol", "transmethylcyclohexanol"]
RATIOS = ["R1", "R2", "R3"]
SERIES = ["I", "II", "III"]
KEY = ["scale", "proc", "mpf", "solver", "grid"]
# Smallest non-zero distance between grid positions (one 1H step, ppm), see DATA_SUMMARY.md.
STEP_1H = 0.0078273

CONFIG_RE = re.compile(
    r"max_peak_(?P<mpf>[^_]+)_md_(?P<md>[^_]+)_p_(?P<p>\d+)_(?P<solver>deconv|constrained|magnetstein)"
    r"(?P<scale>(?:_scale_[^_]+_[^_]+)*)(?:_grid_(?P<grid>[0-9.]+))?$")


def gt_path(mixture, gt_kind):
    suffix = "_gt_integrated.csv" if gt_kind == "integrated" else "_gt.csv"
    return DATA / f"mixture_{mixture}{suffix}"


def read_gt(mixture, gt_kind):
    return pd.read_csv(gt_path(mixture, gt_kind))[COMPONENTS].iloc[0].to_numpy(float)


def parse_path(path):
    """Configuration of one result file, from its folder names."""
    p = Path(path)
    m = CONFIG_RE.match(p.parent.name)
    if m is None:
        raise ValueError(f"unrecognised result folder: {p.parent}")
    grid = m["grid"] or "0.1"
    return dict(proc=p.parents[4].name.removeprefix(f"{CROP}_"),
                mixture=p.parents[2].name.removeprefix("grid_mixture_"),
                mpf=m["mpf"], md=m["md"], solver=m["solver"], grid=grid, scale=scale_label(m["scale"]),
                expected_rows=len(grid_values(None if m["grid"] is None else float(grid))) ** 2)


def scale_label(tag):
    """'_scale_13C_10' -> '13C=10'; '' -> 'none' (several scalings joined by ',')."""
    parts = tag.split("_scale_")[1:]
    return ",".join(p.replace("_", "=", 1) for p in parts) or "none"


def transport_reach(solver, c_exp, c_theo):
    """Largest distance over which matching a mixture and a component unit beats discarding both."""
    if solver == "magnetstein":
        return c_exp + c_theo
    return np.minimum(c_exp, c_theo)


def load(mixtures, gt_kind, proc=None, scale=None, min_reach_steps=1.0, verbose=True):
    """All grid points of the given mixtures, with their L1 distance to the ground truth."""
    gts = {m: read_gt(m, gt_kind) for m in mixtures}
    frames, n_start, n_reach = [], 0, 0
    for path in sorted(glob(str(RESULTS / f"{CROP}_*/T2/grid_mixture_*/cutting_plane/*/grid_*.csv"))):
        cfg = parse_path(path)
        if cfg["mixture"] not in gts or (proc and cfg["proc"] != proc) or (scale and cfg["scale"] != scale):
            continue
        df = pd.read_csv(path)
        if list(df.columns[2:2 + len(COMPONENTS)]) != COMPONENTS:
            raise SystemExit(f"{path}: component columns do not match {COMPONENTS}")
        if len(df) != cfg["expected_rows"]:
            print(f"skipped, incomplete ({len(df)} of {cfg['expected_rows']} rows): {path}")
            continue
        reach = transport_reach(cfg["solver"], df.experimental_trash_cost, df.theoretical_trash_cost)
        no_reach = (reach < min_reach_steps * STEP_1H - 1e-12).to_numpy()
        n_reach += int(no_reach.sum())
        df = df[~no_reach].reset_index(drop=True)
        x = df[COMPONENTS].to_numpy(float)
        start = np.all(np.abs(x - 1 / 3) < 1e-6, axis=1)
        n_start += int(start.sum())
        df = df[~start].copy()
        x = x[~start]
        df["sum"] = x.sum(axis=1)
        w = x / df["sum"].to_numpy()[:, None]
        df[COMPONENTS] = w
        df["L1"] = np.abs(w - gts[cfg["mixture"]]).sum(axis=1)
        df["certified"] = df.message.str.contains("certified=True")
        for k in ("scale", "proc", "mixture", "mpf", "solver", "grid"):
            df[k] = cfg[k]
        frames.append(df)
    if not frames:
        raise SystemExit(f"no complete result files for mixtures {mixtures}")
    a = pd.concat(frames, ignore_index=True)
    if verbose:
        print(f"grid points: {len(a)}, uncertified: {(~a.certified).sum()}, "
              f"dropped below transport reach: {n_reach}, start points (all 1/3): {n_start}, "
              f"raw sum of proportions: {a['sum'].min():.4f}-{a['sum'].max():.4f} "
              f"({(a['sum'] < 0.999).sum()} points below 0.999, normalised)")
    return a, gts


def l1_table(g):
    """L1 of each mixture (columns) at each trash-cost pair (rows) of one configuration."""
    return g.pivot_table(index=["experimental_trash_cost", "theoretical_trash_cost"],
                         columns="mixture", values="L1")


def summarise(a, mixtures):
    out = []
    for k, g in a.groupby(KEY):
        piv = l1_table(g)
        if set(piv.columns) != set(mixtures):
            continue
        piv = piv.dropna()  # pairs dropped as start points for one mixture are not shared
        best = piv.mean(axis=1).idxmin()
        rec = dict(zip(KEY, k))
        rec["shared (exp,theo)"] = f"({best[0]:.3f},{best[1]:.3f})"
        rec["mean L1 shared"] = piv.loc[best].mean()
        for m in mixtures:
            rec[f"{m} shared"] = piv.loc[best, m]
            rec[f"{m} oracle"] = g[g.mixture == m].L1.min()
            rec[f"{m} median"] = g[g.mixture == m].L1.median()
        out.append(rec)
    return pd.DataFrame(out).sort_values("mean L1 shared")


def estimates_at(a, cfg, pair, mixtures):
    """Rows of `a` for configuration `cfg` (dict over KEY) at one trash-cost pair."""
    g = a[np.logical_and.reduce([a[k] == cfg[k] for k in KEY])]
    g = g[np.isclose(g.experimental_trash_cost, pair[0]) & np.isclose(g.theoretical_trash_cost, pair[1])]
    return {m: g[g.mixture == m].iloc[0] for m in mixtures}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-gt", choices=["integrated", "molar"], default="integrated",
                        help="ground truth (default integrated; available for series I only)")
    parser.add_argument("-series", choices=SERIES, default="I", help="solvent series (default I)")
    parser.add_argument("-min_reach_steps", type=float, default=1.0,
                        help="drop grid points whose transport reach is below this many 1H grid "
                             "steps (default 1; 0 keeps all points)")
    parser.add_argument("-scale", default=None,
                        help="only this position scaling: 13C=10 or none (default: both)")
    parser.add_argument("-proc", default=None,
                        help="only this processing, e.g. clipped_thr_5 (default: all)")
    args = parser.parse_args()
    mixtures = [f"{r}-{args.series}" for r in RATIOS]
    missing = [str(gt_path(m, args.gt)) for m in mixtures if not gt_path(m, args.gt).exists()]
    if missing:
        raise SystemExit(f"no ground truth file: {', '.join(missing)}")

    a, gts = load(mixtures, args.gt, args.proc, args.scale, args.min_reach_steps)
    t = summarise(a, mixtures)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.round(3).to_string(index=False))

    print()
    for solver in sorted(t.solver.unique()):
        best = t[t.solver == solver].iloc[0]
        pair = tuple(map(float, best["shared (exp,theo)"].strip("()").split(",")))
        print(f"{solver}: best configuration scale {best.scale}, {best.proc}, mpf {best.mpf}, grid {best.grid}, "
              f"shared trash costs {best['shared (exp,theo)']}")
        for m, r in estimates_at(a, best, pair, mixtures).items():
            print(f"   {m:7s} est {np.round(r[COMPONENTS].to_numpy(float), 3)}  "
                  f"gt {np.round(gts[m], 3)}  L1 {r.L1:.3f}")


if __name__ == "__main__":
    main()
