"""Parity plots of the terpenes 2D grid results against the ground truth.

For each solver, mixture and component the plotted estimate is the median over
the trash-cost grid of the normalised proportions; the error bar spans the
minimum to maximum over the grid (all 400 grid points, for every solver).

Two references:
  - intensity ground truth: w_s = A_s |S_s| / sum_k A_k |S_k|, where |S_s| is
    the total intensity of component s as loaded by run_grid_gt.py (after the
    noise threshold K and the max_peak_fraction cut). This is what the solvers
    estimate, since every spectrum is normalised.
  - concentration ground truth: A_s / sum_k A_k. The estimates are converted
    with c_s = (w_s / |S_s|) / sum_k (w_k / |S_k|).

A is the mixing matrix of Terpenes_US_2D.mat. deconv and constrained give the
same proportions on this dataset, so constrained is not plotted separately.

Usage:
  python plot_terpenes_parity.py            # K=5, max_peak_fraction=0
  python plot_terpenes_parity.py -K 4 -mpf 0
"""

import argparse
import os
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio


# Error bars of the parity plots: drawn above the marker with a thin outline in the
# surface colour, so that a min-max range shorter than the marker stays visible.
BAR_WIDTH = 2.5
BAR_CAP = 4


def bars_on_top(eb):
    """Raise the bars and caps of an errorbar container above its marker.

    A container whose min-max ranges are all below 1e-4 (0.01 percentage points;
    e.g. decoys estimated at about 0 at every grid point) gets no bars or caps.
    """
    segments = [seg for col in eb[2] for seg in col.get_segments()]
    if all(np.ptp(np.asarray(seg)[:, 1]) < 1e-4 for seg in segments):
        for artist in list(eb[1]) + list(eb[2]):
            artist.set_visible(False)
        return
    # The bar gets a surface-coloured outline so it shows on top of the same-coloured
    # marker; the caps do not (outlined caps inside the marker read as stripes).
    for cap in eb[1]:
        cap.set_zorder(4)
    for bar in eb[2]:
        bar.set_zorder(4)
        bar.set_path_effects([pe.Stroke(linewidth=BAR_WIDTH + 2, foreground=SURFACE), pe.Normal()])

MAT_PATH = "Data/Data_bifrost_terpenes_US/Data2D/Terpenes_US_2D.mat"
COMPONENTS = ["alpha_terpinolene", "beta_caryophyllene", "limonene", "nerol"]
LABELS = {"alpha_terpinolene": "α-terpinolene", "beta_caryophyllene": "β-caryophyllene",
          "limonene": "limonene", "nerol": "nerol"}
MAT_COLUMNS = [2, 3, 0, 1]  # position of each component in the .mat file (limonene, nerol, a-terp, b-caryo)
SOLVERS = {"deconv": "deconv (= constrained)", "magnetstein": "magnetstein"}

# Categorical colours validated for all pairs (light surface); marker shapes are the
# secondary encoding required by the colour-vision-deficiency check.
COLORS = {"alpha_terpinolene": "#2a78d6", "beta_caryophyllene": "#eda100",
          "limonene": "#1baf7a", "nerol": "#e34948"}
MARKERS = {"alpha_terpinolene": "o", "beta_caryophyllene": "s", "limonene": "^", "nerol": "D"}
SURFACE = "#fcfcfb"
TEXT = "#1f1f1e"
TEXT_SECONDARY = "#5f5e5a"
GRID = "#e4e3df"


def component_masses(k, mpf):
    masses = []
    for c in COMPONENTS:
        df = pd.read_csv(f"Data/Terpenes/2D_clipped_thr_{k}/components/{c}.csv.gz")
        if mpf:
            df = df[df.i > df.i.max() * mpf]
        masses.append(df.i.sum())
    return np.array(masses)


def collect(k, mpf):
    A = sio.loadmat(MAT_PATH)["A"][:, MAT_COLUMNS]
    masses = component_masses(k, mpf)
    rows = []
    for solver in SOLVERS:
        for n in range(1, A.shape[0] + 1):
            pattern = (f"Results/Terpenes/2D_clipped_thr_{k}/T2/grid_mixture_{n}/cutting_plane/"
                       f"max_peak_{float(mpf)}_md_0.1_p_1_{solver}/grid_{solver}.csv")
            paths = glob(pattern)
            if not paths:
                raise SystemExit(f"missing results: {pattern}")
            df = pd.read_csv(paths[0])
            w = df[COMPONENTS].to_numpy()
            w = w / w.sum(axis=1, keepdims=True)
            c = w / masses
            c = c / c.sum(axis=1, keepdims=True)
            gt_w = A[n - 1] * masses / (A[n - 1] * masses).sum()
            gt_c = A[n - 1] / A[n - 1].sum()
            for j, comp in enumerate(COMPONENTS):
                for ref, est, gt in (("intensity", w[:, j], gt_w[j]), ("concentration", c[:, j], gt_c[j])):
                    rows.append(dict(solver=solver, mixture=n, component=comp, reference=ref,
                                     ground_truth=gt, median=np.median(est),
                                     min=est.min(), max=est.max(), grid_points=len(est)))
    return pd.DataFrame(rows)


def plot(df, k, mpf, out_path):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    refs = [("intensity", "intensity ground truth"), ("concentration", "concentration ground truth")]
    fig, axes = plt.subplots(len(SOLVERS), 2, figsize=(10, 10), facecolor=SURFACE)
    lim = 1.08 * max(df["max"].max(), df["ground_truth"].max())

    for r, (solver, solver_label) in enumerate(SOLVERS.items()):
        for col, (ref, ref_label) in enumerate(refs):
            ax = axes[r, col]
            ax.set_facecolor(SURFACE)
            ax.plot([0, lim], [0, lim], color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
            ax.grid(color=GRID, lw=0.6, zorder=0)
            sub = df[(df.solver == solver) & (df.reference == ref)]
            for comp in COMPONENTS:
                s = sub[sub.component == comp]
                eb = ax.errorbar(s.ground_truth, s["median"],
                            yerr=[s["median"] - s["min"], s["max"] - s["median"]],
                            fmt=MARKERS[comp], ms=12, color=COLORS[comp], mec=SURFACE, mew=1.5,
                            ecolor=COLORS[comp], elinewidth=BAR_WIDTH, capsize=BAR_CAP,
                            capthick=BAR_WIDTH, zorder=3, label=LABELS[comp])
                bars_on_top(eb)
            mae = 100 * np.abs(sub["median"] - sub.ground_truth).mean()
            worst = 100 * np.abs(sub["median"] - sub.ground_truth).max()
            ax.text(0.03, 0.97, f"mean |error| {mae:.2f} pp\nlargest |error| {worst:.2f} pp",
                    transform=ax.transAxes, va="top", ha="left", color=TEXT, fontsize=9)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_aspect("equal")
            ax.set_xlabel(f"{ref_label} (fraction)")
            ax.set_ylabel(f"estimated fraction, {solver_label}")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    # Plain marker handles: the errorbar handles would carry the bars into the legend.
    handles = [plt.Line2D([], [], ls="", marker=MARKERS[c], ms=11, mfc=COLORS[c], mec=SURFACE)
               for c in COMPONENTS]
    labels = [LABELS[c] for c in COMPONENTS]
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.955),
               labelcolor=TEXT)
    mpf_text = "no max_peak_fraction cut" if not mpf else f"max_peak_fraction {mpf}"
    fig.suptitle(f"Terpenes 2D HSQC: estimated vs true proportions (noise threshold {k}σ, {mpf_text})",
                 color=TEXT, fontsize=12, y=0.985)
    fig.text(0.5, 0.008, "Markers: median over the trash-cost grid (5 mixtures × 4 components); "
             "dashed line: perfect agreement.\n"
             "Bars: min–max over the grid.",
             ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-K", type=int, default=5, help="noise threshold of the input spectra (default 5)")
    parser.add_argument("-mpf", type=float, default=0, help="max_peak_fraction of the runs (default 0)")
    parser.add_argument("-out", default="Figures/Terpenes/plots", help="output folder (PNG; the CSV goes to <out>/csv)")
    args = parser.parse_args()

    os.makedirs(f"{args.out}/csv", exist_ok=True)
    df = collect(args.K, args.mpf)
    name = f"parity_K{args.K}_mpf{args.mpf}"
    csv_path = f"{args.out}/csv/{name}.csv"
    df.to_csv(csv_path, index=False)
    plot(df, args.K, args.mpf, f"{args.out}/{name}.png")
    print(f"written {args.out}/{name}.png and {csv_path}")


if __name__ == "__main__":
    main()
