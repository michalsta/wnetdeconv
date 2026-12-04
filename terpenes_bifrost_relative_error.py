"""Relative concentration errors of the terpenes 2D results, computed as in the bifrost paper.

The paper's Table 10 reports (A_hat - A) / A * 100 after rescaling each column of
A_hat (one compound over the five solutions) so that its sum equals the true
column sum. This script applies the same normalisation to the wnetdeconv results
so that the two can be compared directly.

The solvers return proportions within each mixture, which carry no information
on the total concentration of a solution. The paper's A_hat does carry it (it
comes from the mixture intensities), so an absolute estimate is rebuilt first:

  --row-scale spectrum (default): A_hat[n, m] = w[n, m] * |X_n| / |S_m|, with |X_n|
      and |S_m| the total intensities of mixture n and component m. Uses the same
      information as the paper (no ground truth beyond the column sums).
  --row-scale truth: A_hat[n, m] = c[n, m] * sum_m A[n, m], with c the molar
      fractions. Uses the true total concentration of each solution, so the
      remaining error is only that of the within-mixture proportions.

The column normalisation is applied separately at every grid point (trash-cost
pair); reported are the median and the min-max range over the grid.

As a reference, the same computation is applied to the exactly correct
proportions. With --row-scale spectrum this is not zero: the mixture intensities
do not scale exactly with the prepared concentrations (by up to about 10 % between
solutions), and that per-solution factor survives the per-compound
normalisation. The paper's own estimate is subject to the same effect.

Usage:
  python terpenes_bifrost_relative_error.py                  # K=5, mpf=0
  python terpenes_bifrost_relative_error.py -K 4 -mpf 0.01 --row-scale truth
"""

import argparse
import os

import numpy as np
import pandas as pd

from terpenes_bifrost import (BIFROST_TABLE10, COMPONENTS, LABELS, SOLVERS, component_masses,
                              concentration_fractions, load_grid, mixing_matrix, mixture_masses)


def absolute_estimate(w, k, mpf, row_scale):
    """A_hat before column normalisation, shape (grid points, solutions, compounds)."""
    A = mixing_matrix()
    if row_scale == "spectrum":
        return w * mixture_masses(k, mpf)[None, :, None] / component_masses(k, mpf)[None, None, :]
    return concentration_fractions(w, k, mpf) * A.sum(axis=1)[None, :, None]


def column_normalise(A_hat):
    """Rescale each compound so that its total over the solutions equals the true total."""
    A = mixing_matrix()
    return A_hat * (A.sum(axis=0) / A_hat.sum(axis=-2))[..., None, :]


def error_floor(k, mpf, row_scale):
    """Relative error (%) of a solver whose proportions are exactly right.

    The exact signal fractions are w[n, m] = A[n, m] |S_m| / sum_k A[n, k] |S_k|. Any
    nonzero result comes from the row scale: with --row-scale spectrum, mixture n
    contributes the factor |X_n| / sum_m A[n, m] |S_m|, which the column
    normalisation cannot remove when it differs between solutions. With
    --row-scale truth the floor is zero.
    """
    A = mixing_matrix()
    w = A * component_masses(k, mpf)
    w = (w / w.sum(axis=1, keepdims=True))[None]
    return (100 * (column_normalise(absolute_estimate(w, k, mpf, row_scale)) - A) / A)[0]


def collect(results, k, mpf, row_scale, solvers):
    A = mixing_matrix()
    floor = error_floor(k, mpf, row_scale)
    rows = []
    for solver in solvers:
        w, grid = load_grid(results, k, mpf, solver)
        err = 100 * (column_normalise(absolute_estimate(w, k, mpf, row_scale)) - A) / A
        for n in range(A.shape[0]):
            for j, comp in enumerate(COMPONENTS):
                e = err[:, n, j]
                rows.append(dict(solver=solver, solution=n + 1, component=comp,
                                 true_mM=A[n, j], rel_error_median=np.median(e),
                                 rel_error_min=e.min(), rel_error_max=e.max(),
                                 bifrost_rel_error=BIFROST_TABLE10[n, j],
                                 floor_rel_error=floor[n, j], grid_points=len(grid)))
    return pd.DataFrame(rows)


def report(df):
    pd.set_option("display.width", 160)
    order = [LABELS[c] for c in COMPONENTS]
    bif = df[df.solver == df.solver.iloc[0]]
    tables = [("reference: exactly correct proportions (error floor of the row scale)", bif,
               "floor_rel_error"),
              ("bifrost (Table 10, wavelet BC-VMFB)", bif, "bifrost_rel_error")]
    tables += [(f"wnetdeconv {s} (median over grid)", df[df.solver == s], "rel_error_median")
               for s in df.solver.unique()]
    for title, sub, col in tables:
        t = sub.assign(component=sub.component.map(LABELS)).pivot(
            index="solution", columns="component", values=col)[order]
        e = np.abs(t.to_numpy())
        print(f"\n{title}: relative error, %")
        print((t.round(2) + 0.0).to_string())  # + 0.0 turns -0.0 into 0.0
        print(f"mean |error| {e.mean():.2f} %, largest |error| {e.max():.2f} %")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-K", type=int, default=5, help="noise threshold of the input spectra (default 5)")
    parser.add_argument("-mpf", type=float, default=0, help="max_peak_fraction of the runs (default 0)")
    parser.add_argument("--row-scale", choices=["spectrum", "truth"], default="spectrum",
                        help="how the total concentration of each solution is obtained (default spectrum)")
    parser.add_argument("-results", default="Results_unscaled", help="results root (default Results_unscaled)")
    parser.add_argument("-solvers", nargs="+", default=SOLVERS, help="solvers to include")
    parser.add_argument("-out", default=None, help="output folder (default <results>/Terpenes/plots)")
    args = parser.parse_args()

    out = args.out or f"{args.results}/Terpenes/plots"
    os.makedirs(out, exist_ok=True)
    df = collect(args.results, args.K, args.mpf, args.row_scale, args.solvers)
    path = f"{out}/bifrost_relative_error_K{args.K}_mpf{args.mpf}_{args.row_scale}.csv"
    df.to_csv(path, index=False)
    print(f"K={args.K}, mpf={args.mpf}, row scale: {args.row_scale}")
    report(df)
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
