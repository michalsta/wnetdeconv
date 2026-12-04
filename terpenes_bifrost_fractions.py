"""Per-solution molar fractions of the bifrost paper's HSQC estimate vs the terpenes 2D results.

The bifrost paper's A_hat (reconstructed from Table 10 as A * (1 + e)) is
converted to molar fractions within each solution, A_hat[n] / sum(A_hat[n]),
and compared with the true fractions A[n] / sum(A[n]) and with the wnetdeconv
molar fractions (signal fractions divided by component intensity, renormalised).
Errors are absolute, in percentage points.

Note that the paper's column normalisation (each compound's total over the
five solutions forced to the true total) used ground truth; converting to
fractions removes the per-solution scale but not that per-compound
correction, so the bifrost numbers here are still not blind.

Usage:
  python terpenes_bifrost_fractions.py              # K=5, mpf=0
  python terpenes_bifrost_fractions.py -K 4 -mpf 0.01
"""

import argparse
import os

import numpy as np
import pandas as pd

from terpenes_bifrost import (COMPONENTS, LABELS, SOLVERS, bifrost_estimate, concentration_fractions,
                              load_grid, mixing_matrix)


def collect(results, k, mpf, solvers):
    A = mixing_matrix()
    gt = A / A.sum(axis=1, keepdims=True)
    B = bifrost_estimate()
    bif = B / B.sum(axis=1, keepdims=True)
    rows = []
    for n in range(A.shape[0]):
        for j, comp in enumerate(COMPONENTS):
            rows.append(dict(method="bifrost", solution=n + 1, component=comp, ground_truth=gt[n, j],
                             median=bif[n, j], min=bif[n, j], max=bif[n, j], grid_points=1))
    for solver in solvers:
        w, grid = load_grid(results, k, mpf, solver)
        c = concentration_fractions(w, k, mpf)
        for n in range(A.shape[0]):
            for j, comp in enumerate(COMPONENTS):
                est = c[:, n, j]
                rows.append(dict(method=solver, solution=n + 1, component=comp, ground_truth=gt[n, j],
                                 median=np.median(est), min=est.min(), max=est.max(),
                                 grid_points=len(grid)))
    df = pd.DataFrame(rows)
    df["error_pp"] = 100 * (df["median"] - df.ground_truth)
    return df


def report(df):
    pd.set_option("display.width", 160)
    order = [LABELS[c] for c in COMPONENTS]
    first = df[df.method == df.method.iloc[0]]
    gt = first.assign(component=first.component.map(LABELS)).pivot(
        index="solution", columns="component", values="ground_truth")[order]
    print("\nground truth: molar fraction, %")
    print((100 * gt).round(2).to_string())
    for method in df.method.unique():
        sub = df[df.method == method]
        sub = sub.assign(component=sub.component.map(LABELS))
        est = sub.pivot(index="solution", columns="component", values="median")[order]
        err = sub.pivot(index="solution", columns="component", values="error_pp")[order]
        title = "bifrost (Table 10, wavelet BC-VMFB)" if method == "bifrost" else \
            f"wnetdeconv {method} (median over grid)"
        e = np.abs(err.to_numpy())
        print(f"\n{title}: molar fraction, %")
        print((100 * est).round(2).to_string())
        print("error, percentage points")
        print(err.round(2).to_string())
        print(f"mean |error| {e.mean():.2f} pp, largest |error| {e.max():.2f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-K", type=int, default=5, help="noise threshold of the input spectra (default 5)")
    parser.add_argument("-mpf", type=float, default=0, help="max_peak_fraction of the runs (default 0)")
    parser.add_argument("-results", default="Results_unscaled", help="results root (default Results_unscaled)")
    parser.add_argument("-solvers", nargs="+", default=SOLVERS, help="solvers to include")
    parser.add_argument("-out", default=None, help="output folder (default <results>/Terpenes/plots)")
    args = parser.parse_args()

    out = args.out or f"{args.results}/Terpenes/plots"
    os.makedirs(out, exist_ok=True)
    df = collect(args.results, args.K, args.mpf, args.solvers)
    path = f"{out}/bifrost_fractions_K{args.K}_mpf{args.mpf}.csv"
    df.to_csv(path, index=False)
    print(f"K={args.K}, mpf={args.mpf}")
    report(df)
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
