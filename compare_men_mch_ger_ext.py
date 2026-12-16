"""Trash-cost dependence of the MEN_MCH_GER results on one grid.

For one processing / max_peak_fraction / grid (default: clipped_thr_5, mpf 0,
the extended 0.005-0.2 grid of run_grid_gt_men_mch_ger.sh PART=extended) and
each solver, prints:

  - the trash-cost pair that minimises the mean L1 over the selected mixtures
    (see compare_men_mch_ger.py), on the whole grid and, for grids larger than
    the default, restricted to trash costs <= 0.1;
  - the estimates at that pair and each mixture's own best pair;
  - the mean L1 along the diagonal (equal experimental and theoretical cost),
    every fourth grid value.

Usage:
  python compare_men_mch_ger_ext.py
  python compare_men_mch_ger_ext.py -grid 0.1
  python compare_men_mch_ger_ext.py -gt molar -series II
  python compare_men_mch_ger_ext.py -scale none
"""

import argparse

import numpy as np

from compare_men_mch_ger import COMPONENTS, RATIOS, SERIES, gt_path, l1_table, load


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-min_reach_steps", type=float, default=1.0,
                        help="drop grid points whose transport reach is below this many 1H grid "
                             "steps (default 1; 0 keeps all points; see compare_men_mch_ger.py)")
    parser.add_argument("-scale", default="13C=10", help="position scaling: 13C=10 (default) or none")
    parser.add_argument("-proc", default="clipped_thr_5", help="processing (default clipped_thr_5)")
    parser.add_argument("-mpf", default="0.0", help="max_peak_fraction as in the folder name (default 0.0)")
    parser.add_argument("-grid", default="0.2", help="largest trash cost of the grid (default 0.2)")
    parser.add_argument("-gt", choices=["integrated", "molar"], default="integrated",
                        help="ground truth (default integrated; available for series I only)")
    parser.add_argument("-series", choices=SERIES, default="I", help="solvent series (default I)")
    args = parser.parse_args()
    mixtures = [f"{r}-{args.series}" for r in RATIOS]
    missing = [str(gt_path(m, args.gt)) for m in mixtures if not gt_path(m, args.gt).exists()]
    if missing:
        raise SystemExit(f"no ground truth file: {', '.join(missing)}")

    a, gts = load(mixtures, args.gt, args.proc, args.scale, args.min_reach_steps)
    a = a[(a.mpf == args.mpf) & (a.grid == args.grid)]
    if a.empty:
        raise SystemExit(f"no results for scale {args.scale}, {args.proc}, mpf {args.mpf}, grid {args.grid}")

    for solver in ("deconv", "constrained", "magnetstein"):
        g = a[a.solver == solver]
        if g.mixture.nunique() < len(mixtures):
            print(f"\n{solver}: results missing for some of {mixtures}")
            continue
        piv = l1_table(g).dropna()
        mean = piv.mean(axis=1)
        best = mean.idxmin()
        line = f"\n{solver}: best shared pair {best[0]:.3f},{best[1]:.3f}, mean L1 {mean[best]:.3f}"
        if float(args.grid) > 0.1:
            inner = mean[[e <= 0.1 + 1e-9 and t <= 0.1 + 1e-9 for e, t in mean.index]]
            ib = inner.idxmin()
            line += f" | restricted to <= 0.1: {ib[0]:.3f},{ib[1]:.3f}, mean L1 {inner[ib]:.3f}"
        print(line)
        rows = g.set_index(["mixture", "experimental_trash_cost", "theoretical_trash_cost"])
        for m in mixtures:
            x = rows.loc[(m, *best), COMPONENTS].to_numpy(float)
            own = piv[m].idxmin()
            print(f"   {m:7s} est {x.round(3)} gt {gts[m].round(3)} L1 {piv.loc[best, m]:.3f} | "
                  f"own best {own[0]:.3f},{own[1]:.3f} L1 {piv.loc[own, m]:.3f}")
        diag = [(e, v) for (e, t), v in mean.items() if np.isclose(e, t)]
        print("   diagonal mean L1:", " ".join(f"{e:.3f}:{v:.3f}" for e, v in diag[1::4]))


if __name__ == "__main__":
    main()
