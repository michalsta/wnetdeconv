"""Parity plots of the MEN_MCH_GER grid results against the ground truth.

Results of run_grid_gt_men_mch_ger.sh. Columns: solvent series I (CDCl3), II (about
49:51 CDCl3:toluene-d8) and III (about 23:77); the component spectra were recorded
in CDCl3. Rows: solvers.

Ground truth (Data/MEN_MCH_GER, see gt_molar.md):
  - hollow markers: nominal molar fractions from the sample preparation sheet
    (mixture_<R>-<S>_gt.csv), all nine mixtures;
  - filled markers: normalised integrals (mixture_<R>-I_gt_integrated.csv), series I only.
The solvers return fractions of the positive HSQC signal, which are not converted to
molar fractions.

Plotted estimate: median of the normalised proportions over the grid points of one
result file; error bar: minimum to maximum over the same points. Two kinds of grid
point are dropped, as in compare_men_mch_ger.py:
  - points whose transport reach (min(C_exp, C_theo) for deconv and constrained,
    C_exp + C_theo for magnetstein) is below -min_reach_steps 1H grid steps
    (default 1 step, 0.0078273 ppm): only peaks at exactly the same position can be
    matched there and the proportions are barely constrained by the data. With the
    default this drops every deconv and constrained point with a trash cost of 0.005
    on either axis, and no magnetstein point;
  - points where the proportions are exactly 1/3 each: the objective does not depend
    on the proportions and the solver returns its starting point.
The numbers of dropped points are printed; the footer states the filter.

Usage:
  python plot_men_mch_ger_parity.py                              # clipped_thr_5, mpf 0, grid 0.005-0.1
  python plot_men_mch_ger_parity.py -grid 0.2                    # clipped_thr_5, grid 0.005-0.2, md 0.2
  python plot_men_mch_ger_parity.py -proc clipped -mpf 0.05
  python plot_men_mch_ger_parity.py -solvers deconv constrained magnetstein
  python plot_men_mch_ger_parity.py -scale none                  # results of SCALE=none runs

-scale selects the position scaling of the runs (-scale_nucl of run_grid_gt.py):
13C=10 (default; 13C positions divided by 10) or none. Figures of unscaled runs
get the suffix _scale_none.
"""

import argparse
import os
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_men_mch_ger import STEP_1H, transport_reach
from plot_terpenes_parity import SURFACE, TEXT, TEXT_SECONDARY, GRID, BAR_WIDTH, BAR_CAP, bars_on_top

DATA = "Data/MEN_MCH_GER"
CROP = "2D_1H(0,140)_13C(0,8)"
COMPONENTS = ["geraniol", "menthol", "transmethylcyclohexanol"]
LABELS = {"geraniol": "geraniol", "menthol": "menthol", "transmethylcyclohexanol": "trans-2-methylcyclohexanol"}
# Same three categorical slots as plot_benzenes_parity.py.
COLORS = {"geraniol": "#2a78d6", "menthol": "#eb6834", "transmethylcyclohexanol": "#1baf7a"}
MIX_MARKERS = {"R1": "o", "R2": "s", "R3": "^"}
# Horizontal offset of each component's marker: several components share a ground-truth
# value (1/3 in R1; 0.3125 in R2 and R3), and their bars would otherwise overlap.
DODGE = {"geraniol": -0.012, "menthol": 0.0, "transmethylcyclohexanol": 0.012}
MIX_LABELS = {"R1": "R1 (Ger:Men:MCH 1:1:1)", "R2": "R2 (10:1:5)", "R3": "R3 (5:10:1)"}
SERIES = {"I": "series I (CDCl₃)", "II": "series II (CDCl₃:toluene-d₈ ≈ 49:51)",
          "III": "series III (CDCl₃:toluene-d₈ ≈ 23:77)"}
SOLVER_LABELS = {"deconv": "deconv", "constrained": "constrained", "magnetstein": "magnetstein"}


# Results-folder suffix and title text of each position scaling.
SCALE_TAGS = {"13C=10": "_scale_13C_10", "none": ""}
SCALE_TEXT = {"13C=10": "13C positions ÷ 10", "none": "13C positions unscaled"}


def result_path(proc, mpf, solver, mixture, grid, scale):
    md = "0.2" if grid == "0.2" else "0.1"
    tag = "_grid_0.2" if grid == "0.2" else ""
    pattern = (f"Results/MEN_MCH_GER/{CROP}_{proc}/T2/grid_mixture_{mixture}/cutting_plane/"
               f"max_peak_{mpf}_md_{md}_p_1_{solver}{SCALE_TAGS[scale]}{tag}/grid_{solver}.csv")
    paths = glob(pattern.replace("[", "[[]"))
    if len(paths) != 1:
        raise SystemExit(f"expected one result file for {pattern}, found {len(paths)}")
    return paths[0]


def collect(proc, mpf, solvers, grid, scale, min_reach_steps):
    rows = []
    for series in SERIES:
        for r in MIX_MARKERS:
            mixture = f"{r}-{series}"
            gts = [("molar", f"{DATA}/mixture_{mixture}_gt.csv")]
            integrated = f"{DATA}/mixture_{mixture}_gt_integrated.csv"
            if os.path.exists(integrated):
                gts.append(("integrated", integrated))
            for solver in solvers:
                path = result_path(proc, mpf, solver, mixture, grid, scale)
                df = pd.read_csv(path)
                if list(df.columns[2:2 + len(COMPONENTS)]) != COMPONENTS:
                    raise SystemExit(f"{path}: component columns do not match {COMPONENTS}")
                reach = transport_reach(solver, df.experimental_trash_cost, df.theoretical_trash_cost)
                no_reach = (reach < min_reach_steps * STEP_1H - 1e-12).to_numpy()
                df = df[~no_reach]
                w = df[COMPONENTS].div(df[COMPONENTS].sum(axis=1), axis=0)
                start_point = np.all(np.abs(w.to_numpy() - 1 / 3) < 1e-6, axis=1)
                w = w[~start_point]
                for gt_kind, gt_path in gts:
                    gt = pd.read_csv(gt_path).iloc[0]
                    for comp in COMPONENTS:
                        rows.append(dict(series=series, mixture=mixture, ratio=r, gt_kind=gt_kind,
                                         solver=solver, component=comp, ground_truth=gt[comp],
                                         median=w[comp].median(), min=w[comp].min(), max=w[comp].max(),
                                         grid_points=len(w), dropped_no_reach=int(no_reach.sum()),
                                         dropped_start_points=int(start_point.sum())))
    return pd.DataFrame(rows)


def plot(df, solvers, title, region, out_path):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(len(solvers), len(SERIES), figsize=(15, 5.1 * len(solvers) + 0.6),
                             facecolor=SURFACE, squeeze=False)
    lim = 1.04  # room for a marker at 1.0

    for row, solver in enumerate(solvers):
        for col, series in enumerate(SERIES):
            ax = axes[row, col]
            ax.set_facecolor(SURFACE)
            ax.plot([0, lim], [0, lim], color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
            ax.grid(color=GRID, lw=0.6, zorder=0)
            sub = df[(df.solver == solver) & (df.series == series)]
            for _, p in sub.iterrows():
                color = COLORS[p.component]
                molar = p.gt_kind == "molar"
                eb = ax.errorbar([p.ground_truth + DODGE[p.component]], [p["median"]],
                                 yerr=[[p["median"] - p["min"]], [p["max"] - p["median"]]],
                                 fmt=MIX_MARKERS[p.ratio], ms=12,
                                 mfc=SURFACE if molar else color, mec=color if molar else SURFACE,
                                 mew=2.2 if molar else 1.5, color=color, ecolor=color,
                                 elinewidth=BAR_WIDTH, capsize=BAR_CAP, capthick=BAR_WIDTH, zorder=3)
                bars_on_top(eb)
            lines = []
            for kind, label in (("integrated", "integrated gt"), ("molar", "molar gt")):
                s = sub[sub.gt_kind == kind]
                if len(s):
                    e = 100 * (s["median"] - s.ground_truth).abs()
                    lines.append(f"{label}: mean |error| {e.mean():.1f} pp, largest {e.max():.1f} pp")
            # The error summary goes in the panel title: no corner of the series III panels is free.
            stats = "\n".join(lines)
            ax.set_xlim(-0.02, lim)
            ax.set_ylim(-0.02, lim)
            ax.set_aspect("equal")
            ax.set_xlabel("ground truth (fraction)")
            ax.set_ylabel(f"estimated fraction, {SOLVER_LABELS[solver]}")
            ax.set_title(f"{SERIES[series]}\n{stats}" if row == 0 else stats, color=TEXT, fontsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    handles = [plt.Line2D([], [], ls="", marker="o", ms=11, mfc=COLORS[c], mec=SURFACE, label=LABELS[c])
               for c in COMPONENTS]
    # Legend columns (filled column by column): components, mixtures, ground truths.
    handles += [plt.Line2D([], [], ls="", marker=m, ms=10, mfc=TEXT_SECONDARY, mec=SURFACE, label=MIX_LABELS[r])
                for r, m in MIX_MARKERS.items()]
    handles += [plt.Line2D([], [], ls="", marker="o", ms=10, mfc=TEXT_SECONDARY, mec=SURFACE,
                           label="filled: integrated gt (series I only)"),
                plt.Line2D([], [], ls="", marker="o", ms=10, mfc=SURFACE, mec=TEXT_SECONDARY, mew=2.2,
                           label="hollow: nominal molar gt"),
                plt.Line2D([], [], ls="", label="")]
    top = 1 - 0.45 / fig.get_figheight()
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, top), labelcolor=TEXT, fontsize=9)
    fig.suptitle(title, color=TEXT, fontsize=12, y=0.995)
    footer = (f"Markers: median over {region}; bars: min–max over the same points; dashed line: "
              "perfect agreement.\nEstimates are fractions of the positive HSQC signal, not converted "
              "to molar fractions. Markers are offset horizontally by ±0.012 per component for readability.")
    fig.text(0.5, 0.006, footer, ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    bottom = (0.5 + 0.16 * footer.count("\n")) / fig.get_figheight()
    fig.tight_layout(rect=(0, bottom, 1, top - 0.55 / fig.get_figheight()))
    fig.subplots_adjust(hspace=0.3)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-proc", default="clipped_thr_5",
                        choices=["clipped_thr_5", "clipped", "baseline_median"],
                        help="processing of the spectra (default clipped_thr_5)")
    parser.add_argument("-mpf", default=None,
                        help="max_peak_fraction of the results (default: 0.0 for clipped_thr_5, else 0.1)")
    parser.add_argument("-grid", default="0.1", choices=["0.1", "0.2"],
                        help="trash-cost grid: 0.1 (0.005-0.1, md 0.1) or 0.2 (0.005-0.2, md 0.2; "
                             "clipped_thr_5 only)")
    parser.add_argument("-min_reach_steps", type=float, default=1.0,
                        help="drop grid points whose transport reach is below this many 1H grid steps "
                             "(default 1; 0 keeps all points; see compare_men_mch_ger.py)")
    parser.add_argument("-scale", default="13C=10", choices=list(SCALE_TAGS),
                        help="position scaling of the runs: 13C=10 (default) or none")
    parser.add_argument("-solvers", nargs="+", default=["deconv", "magnetstein"],
                        choices=list(SOLVER_LABELS), help="rows of the figure (default deconv magnetstein)")
    args = parser.parse_args()
    mpf = args.mpf or ("0.0" if args.proc == "clipped_thr_5" else "0.1")

    df = collect(args.proc, mpf, args.solvers, args.grid, args.scale, args.min_reach_steps)
    grid_text = "0.005–0.2, max_distance 0.2" if args.grid == "0.2" else "0.005–0.1, max_distance 0.1"
    n_points = 1600 if args.grid == "0.2" else 400
    if args.min_reach_steps > 0:
        region = (f"the {n_points} grid points (trash costs {grid_text}),\nexcept those whose transport reach "
                  f"is below {args.min_reach_steps:g} ¹H grid step(s) ({args.min_reach_steps * STEP_1H:.4f} ppm; "
                  f"reach = min(C_exp, C_theo) for deconv/constrained, C_exp + C_theo for magnetstein)")
    else:
        region = f"all {n_points} grid points (trash costs {grid_text})"
    title = (f"MEN_MCH_GER 2D HSQC deconvolution ({args.proc}, max_peak_fraction {mpf}, "
             f"{SCALE_TEXT[args.scale]}): "
             f"estimated vs true proportions")
    name = f"parity_MEN_MCH_GER_{args.proc}_mpf_{mpf}" + ("_grid_0.2" if args.grid == "0.2" else "")
    if args.solvers != ["deconv", "magnetstein"]:
        name += "_" + "_".join(args.solvers)
    if args.scale != "13C=10":
        name += f"_scale_{args.scale}"
    if args.min_reach_steps != 1.0:
        name += f"_reach_{args.min_reach_steps:g}"
    out = f"Figures/2D_plots/{name}"
    csv_path = f"Figures/2D_plots/csv/{name}.csv"
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    plot(df, args.solvers, title, region, f"{out}.png")
    d = df.drop_duplicates(["mixture", "solver"])
    for solver, n in d.groupby("solver").dropped_no_reach.sum().items():
        if n:
            print(f"dropped {n} grid points below the transport reach: {solver}")
    if df.dropped_start_points.any():
        d = d[d.dropped_start_points > 0]
        for _, r in d.iterrows():
            print(f"dropped {r.dropped_start_points} start-point grid points: {r.solver} {r.mixture}")
    print(f"written {out}.png and {csv_path}")


if __name__ == "__main__":
    main()
