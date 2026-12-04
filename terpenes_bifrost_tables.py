"""Markdown tables comparing the bifrost paper (Table 10, real HSQC) with the terpenes 2D results.

Two comparisons, for every noise threshold K and max_peak_fraction found in the
results folder:

  1. Per-compound normalisation, as in the paper: absolute estimates are rebuilt,
     each compound's five estimates are rescaled so that their sum equals the true
     sum, and the relative error (A_hat - A) / A is reported in %. See
     terpenes_bifrost_relative_error.py for the two row scales (spectrum, truth)
     and for the error floor of exactly correct proportions.
  2. Per-solution molar fractions: the paper's A_hat is converted to fractions
     within each solution and compared with the true molar fractions, as are the
     wnetdeconv estimates (converted from signal to molar fractions). Errors in
     percentage points. See terpenes_bifrost_fractions.py.

wnetdeconv values are medians over the trash-cost grid; the grid range is
reported in the summaries.

Usage:
  python terpenes_bifrost_tables.py
  python terpenes_bifrost_tables.py -results Results_unscaled -out Results_unscaled/Terpenes/bifrost_comparison.md
"""

import argparse
import os
from glob import glob

import numpy as np

import terpenes_bifrost_fractions as fractions
import terpenes_bifrost_relative_error as relerr
from terpenes_bifrost import COMPONENTS, LABELS, mixing_matrix

SOLVER_ORDER = ["deconv", "constrained", "magnetstein"]
SETTINGS_ORDER = [(5, 0.0), (5, 0.01), (4, 0.0), (4, 0.01), (6, 0.0), (6, 0.01)]


def available(results):
    """Settings (K, mpf) and solvers for which all five mixtures have results."""
    found = {}
    for k, mpf in SETTINGS_ORDER:
        solvers = []
        for s in SOLVER_ORDER:
            pattern = (f"{results}/Terpenes/2D_clipped_thr_{k}/T2/grid_mixture_*/cutting_plane/"
                       f"max_peak_{mpf}_md_0.1_p_1_{s}/grid_{s}.csv")
            if len(glob(pattern)) == mixing_matrix().shape[0]:
                solvers.append(s)
        if solvers:
            found[(k, mpf)] = solvers
    return found


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def f2(x):
    return f"{x + 0.0:.2f}"  # + 0.0 turns -0.0 into 0.0


def setting_name(k, mpf):
    return f"K = {k}, max_peak_fraction = {mpf:g}"


def relative_error_section(results, settings):
    out = ["## 1. Per-compound normalisation (the paper's metric)", "",
           "Relative error (Â − A) / A in %, after rescaling each compound's five estimates so that "
           "their sum equals the true sum. Positive = overestimated.", "",
           "- **bifrost**: Table 10 of the paper (wavelet-based BC-VMFB, λ = 10σ, one run).",
           "- **floor**: exactly correct proportions put through the same computation with the "
           "spectrum row scale. It is not zero because the measured total intensity of each "
           "mixture deviates from the model prediction by a per-solution factor (up to about 10 %), "
           "which the per-compound normalisation cannot remove.",
           "- **row scale `spectrum`**: total concentration of each solution taken from the mixture "
           "spectrum, Â[n, m] = w[n, m] · |X_n| / |S_m| (same information as the paper).",
           "- **row scale `truth`**: total concentration of each solution taken from the prepared "
           "concentrations; the floor is then zero and only the error of the proportions remains.",
           ""]

    summary = []
    details = []
    for (k, mpf), solvers in settings.items():
        spec = relerr.collect(results, k, mpf, "spectrum", solvers)
        truth = relerr.collect(results, k, mpf, "truth", solvers)
        first = spec[spec.solver == solvers[0]].reset_index(drop=True)

        def stats(values):
            e = np.abs(np.asarray(values))
            return f"{e.mean():.2f} / {e.max():.2f}"

        summary.append([setting_name(k, mpf), "bifrost", stats(first.bifrost_rel_error), "—", "—"])
        summary.append([setting_name(k, mpf), "floor (correct proportions)", stats(first.floor_rel_error),
                        "0.00 / 0.00", "—"])
        for s in solvers:
            a = spec[spec.solver == s]
            b = truth[truth.solver == s]
            width = (a.rel_error_max - a.rel_error_min).max()
            summary.append([setting_name(k, mpf), s, stats(a.rel_error_median), stats(b.rel_error_median),
                            f2(width)])

        header = ["solution", "compound", "true (mM)", "bifrost", "floor"]
        header += [f"{s} (spectrum)" for s in solvers] + [f"{s} (truth)" for s in solvers]
        rows = []
        for i, r in first.iterrows():
            row = [str(r.solution), LABELS[r.component], f"{r.true_mM:g}", f2(r.bifrost_rel_error),
                   f2(r.floor_rel_error)]
            for frame in (spec, truth):
                for s in solvers:
                    sel = frame[(frame.solver == s) & (frame.solution == r.solution)
                                & (frame.component == r.component)]
                    row.append(f2(sel.rel_error_median.iloc[0]))
            rows.append(row)
        details += [f"### 1.{len(details) // 4 + 1} {setting_name(k, mpf)}", "", table(header, rows), ""]

    out += ["### Summary", "",
            "mean |error| / largest |error| over the 20 solution–compound pairs, in %. "
            "Grid range: largest max − min over the 400 grid points of any single pair (spectrum "
            "row scale), in %.", "",
            table(["setting", "method", "spectrum row scale", "truth row scale", "grid range"], summary), ""]
    out += details
    return out


def fractions_section(results, settings):
    out = ["## 2. Per-solution molar fractions", "",
           "Molar fraction of each compound within its solution, in %, and the error against the "
           "true molar fraction A[n, m] / Σₖ A[n, k], in percentage points (pp).", "",
           "- **bifrost**: Â = A · (1 + e/100) reconstructed from Table 10, then normalised within each "
           "solution. This removes the per-solution scale, but Â still contains the paper's "
           "per-compound normalisation, which used the true concentrations; the bifrost values are "
           "therefore not a blind estimate and are the same for every setting.",
           "- **wnetdeconv**: signal fractions converted to molar fractions with "
           "c = (w / |S_m|) / Σₖ (w / |S_k|), |S_m| from the same K and max_peak_fraction; median over "
           "the trash-cost grid.", ""]

    summary = []
    details = []
    for (k, mpf), solvers in settings.items():
        df = fractions.collect(results, k, mpf, solvers)
        bif = df[df.method == "bifrost"].reset_index(drop=True)

        def stats(sub):
            e = np.abs(sub.error_pp.to_numpy())
            return f"{e.mean():.2f} / {e.max():.2f}"

        summary.append([setting_name(k, mpf), "bifrost", stats(bif), "—"])
        for s in solvers:
            sub = df[df.method == s]
            width = 100 * (sub["max"] - sub["min"]).max()
            summary.append([setting_name(k, mpf), s, stats(sub), f2(width)])

        header = ["solution", "compound", "true (%)", "bifrost (%)", "bifrost error (pp)"]
        for s in solvers:
            header += [f"{s} (%)", f"{s} error (pp)"]
        rows = []
        for _, r in bif.iterrows():
            row = [str(r.solution), LABELS[r.component], f2(100 * r.ground_truth), f2(100 * r["median"]),
                   f2(r.error_pp)]
            for s in solvers:
                sel = df[(df.method == s) & (df.solution == r.solution) & (df.component == r.component)]
                row += [f2(100 * sel["median"].iloc[0]), f2(sel.error_pp.iloc[0])]
            rows.append(row)
        details += [f"### 2.{len(details) // 4 + 1} {setting_name(k, mpf)}", "", table(header, rows), ""]

    out += ["### Summary", "",
            "mean |error| / largest |error| over the 20 solution–compound pairs, in pp. "
            "Grid range: largest max − min over the 400 grid points of any single pair, in pp.", "",
            table(["setting", "method", "error (pp)", "grid range (pp)"], summary), ""]
    out += details
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-results", default="Results_unscaled", help="results root (default Results_unscaled)")
    parser.add_argument("-out", default=None,
                        help="output file (default <results>/Terpenes/bifrost_comparison.md)")
    args = parser.parse_args()

    settings = available(args.results)
    if not settings:
        raise SystemExit(f"no complete terpenes results under {args.results}")
    out_path = args.out or f"{args.results}/Terpenes/bifrost_comparison.md"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    lines = ["# Terpenes 2D HSQC: comparison with the bifrost paper (Table 10)", "",
             f"Generated by `terpenes_bifrost_tables.py` from `{args.results}`. Paper: "
             "`Data/data_terpenes/bifrost.pdf`. Ground truth: mixing matrix A of "
             "`Terpenes_US_2D.mat` (see `Data/Terpenes/gt_molar.md`).", "",
             "Settings: " + "; ".join(f"{setting_name(k, m)} ({', '.join(s)})" for (k, m), s in settings.items())
             + ". Every wnetdeconv value is the median over the 400 trash-cost grid points.", "",
             "With max_peak_fraction = 0.01 the 1 % peak cut removes everything the K·σ noise "
             "threshold would remove, so the component spectra are identical for K = 4, 5 and 6; "
             "the mixture spectra are identical too, except mixture 3 at K = 6 and mixture 5 at "
             "K = 5 and 6. The three max_peak_fraction = 0.01 settings therefore differ only in "
             "those mixtures (and, through the per-compound normalisation, slightly in the others "
             "in section 1).", ""]
    lines += relative_error_section(args.results, settings)
    lines += fractions_section(args.results, settings)

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"written {out_path}")


if __name__ == "__main__":
    main()
