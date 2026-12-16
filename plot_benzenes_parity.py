"""Parity plots of the FBrCl_benzen and FBr grid results against the ground truth.

The ground-truth files hold molar fractions (FBr and FBrCl_benzen/mixture_10_5_1:
integrals of separated peaks in the 1D spectra, per proton; mixture_1_1_1: nominal
equal amounts, not measured). Bromo-, chloro- and fluorobenzene each have 5 aromatic
C-H, so for them the signal fraction estimated by the solvers equals the molar
fraction (to the extent that every C-H gives the same response) and no conversion is
applied.

Plotted estimate: median of the normalised proportions over a set of grid points;
error bar: minimum to maximum over the same points.

1D (-dim 1D, results of run_grid_gt_1D.sh):
  - FBrCl_benzen: the whole grid (log-spaced 0.0002-0.02 ppm).
  - FBr: only grid points with min(experimental, theoretical) trash cost >= 0.2 ppm,
    where every solver transports all signal. At lower costs the mixture peaks,
    shifted by 0.026-0.042 ppm relative to the components, are partly trashed.
2D (-dim 2D, results of run_grid_gt.sh on the 2D_baseline_correction_min spectra):
  the whole default grid (0.005-0.1).
2D clipped (-dim 2D_clipped -K K, results of run_grid_gt_benzenes_2D.sh on the
  2D_clipped_thr_K spectra): FBrCl_benzen (both mixtures) and FBrCl_asm
  (mixture_1_1_1), the whole default grid. The FBrCl_asm chlorobenzene spectrum
  was exported on 255 13C rows against 256 in the other files and is resampled
  onto the common axis (Data/FBrCl_asm/resample_chlorobenzene.py); results
  computed from the original file are kept in
  Results_archive/chlorobenzene_255_rows_2026-12-04/FBrCl_asm/chlorobenzene_255_rows/2D_clipped_thr_K_chlorobenzene_255_rows.
2D clipped mixture_1_1_1 (-dim 2D_clipped_1_1_1 -K K): as 2D clipped, but
  mixture_1_1_1 of both datasets only (FBrCl_benzen: nominal gt, FBrCl_asm:
  integrated gt).
2D clipped mixture_1_1_1, ground truths compared (-dim 2D_clipped_1_1_1_gt_compare
  -K K): as 2D clipped mixture_1_1_1, with FBrCl_benzen also plotted against the
  per-proton integrals of separated peaks in its 1D spectrum
  (Data/FBrCl_benzen/mixture_1_1_1_gt_integrated_1D.csv; filled markers) next to the
  nominal ground truth (hollow).
2D clipped mixture_1_1_1, integrated ground truths only (-dim
  2D_clipped_1_1_1_integrated -K K): as the comparison above without the nominal
  FBrCl_benzen ground truth.
2D clipped FBrCl_asm mixture_10_5_1 (-dim 2D_clipped_asm_10_5_1): one column per
  noise threshold (4, 5, 6 sigma), the whole default grid, against the ground truth
  Br:Cl:F = 10:4.04:1 (Data/FBrCl_asm/mixture_10_5_1_gt_Br_Cl_F_10_4.04_1.csv; the order
  is unconfirmed, see the comment at the config).
  gt_notes.md records the ratio as F:Br:Cl, which the spectra contradict (almost no
  fluorobenzene signal); kept as a separate figure until the order is confirmed.
2D clipped mixture_10_5_1 (-dim 2D_clipped_10_5_1 -K K): mixture_10_5_1 of
  FBrCl_benzen (integrated gt) and FBrCl_asm (the Br:Cl:F = 10:4.04:1 gt above),
  the whole default grid.
2D clipped FBr (-dim 2D_clipped_FBr, results of run_grid_gt_benzenes_2D.sh on
  Data/FBr/2D_clipped): max_peak_fraction 0.01 (0.001 is commented out in
  run_grid_gt_benzenes_2D.sh), the whole default grid.

All 2D clipped results are read from the runs with 13C positions divided by 10
(-scale_nucl 13C=10, result folders ending in _scale_13C_10), as run by
run_grid_gt_benzenes_2D.sh.

deconv and constrained differ by at most 0.5 percentage points on these grids, so
constrained is not plotted separately.

Usage:
  python plot_benzenes_parity.py -dim 1D
  python plot_benzenes_parity.py -dim 2D
  python plot_benzenes_parity.py -dim 2D_clipped -K 5
  python plot_benzenes_parity.py -dim 2D_clipped_1_1_1 -K 5
  python plot_benzenes_parity.py -dim 2D_clipped_FBr
  python plot_benzenes_parity.py -dim 2D_clipped_1_1_1_gt_compare -K 5
  python plot_benzenes_parity.py -dim 2D_clipped_1_1_1_integrated -K 5
  python plot_benzenes_parity.py -dim 2D_clipped_asm_10_5_1
  python plot_benzenes_parity.py -dim 2D_clipped_10_5_1 -K 5
"""

import argparse
import os
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_terpenes_parity import SURFACE, TEXT, TEXT_SECONDARY, GRID, BAR_WIDTH, BAR_CAP, bars_on_top

SOLVERS = {"deconv": "deconv (≈ constrained)", "magnetstein": "magnetstein"}
CONFIGS = {
    "1D": dict(
        out="Figures/1D_plots/parity_1D",
        title="1D ¹H deconvolution: estimated vs true proportions",
        datasets={
            "FBrCl_benzen": dict(
                mixtures={"mixture_10_5_1": "integrated", "mixture_1_1_1": "nominal"},
                pattern="Results/{ds}/1D/T2/grid_{mix}/cutting_plane/*_grid_log_0.0002_0.02_20_{solver}/grid_{solver}.csv",
                min_trash=None, region="all grid points (0.0002–0.02 ppm)"),
            "FBr": dict(
                mixtures={"mixture": "integrated"},
                pattern="Results/{ds}/1D/T2/grid_{mix}/cutting_plane/*_grid_log_0.002_0.3_20_{solver}/grid_{solver}.csv",
                min_trash=0.2, region="trash costs ≥ 0.2 ppm (full transport)"),
        }),
    "2D": dict(
        out="Figures/2D_plots/parity_2D_baseline_correction",
        title="2D HSQC deconvolution (2D_baseline_correction_min spectra): estimated vs true proportions",
        datasets={
            "FBrCl_benzen": dict(
                mixtures={"mixture_10_5_1": "integrated", "mixture_1_1_1": "nominal"},
                pattern="Results/{ds}/2D_baseline_correction_min/T2/grid_{mix}/cutting_plane/max_peak_0.15_md_0.1_p_1_{solver}/grid_{solver}.csv",
                min_trash=None, region="all grid points, max_peak_fraction 0.15", text_loc="center right"),
            "FBr": dict(
                mixtures={"mixture": "integrated"},
                pattern="Results/{ds}/2D_baseline_correction_min/T2/grid_{mix}/cutting_plane/max_peak_0.05_md_0.1_p_1_{solver}/grid_{solver}.csv",
                min_trash=None, region="all grid points, max_peak_fraction 0.05"),
        }),
    # {K} is replaced by the -K option.
    "2D_clipped": dict(
        out="Figures/2D_plots/parity_2D_clipped_K{K}",
        title="2D HSQC deconvolution (clipped spectra, noise threshold {K}σ): estimated vs true proportions",
        datasets={
            "FBrCl_benzen": dict(
                mixtures={"mixture_10_5_1": "integrated", "mixture_1_1_1": "nominal"},
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, region="all grid points"),
            "FBrCl_asm": dict(
                mixtures={"mixture_1_1_1": "integrated"},
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, text_loc="upper left",
                region="mixture_1_1_1, all grid points"),
        }),
    # As 2D_clipped, mixture_1_1_1 of both datasets only. {K} is replaced by the -K option.
    "2D_clipped_1_1_1": dict(
        out="Figures/2D_plots/parity_2D_clipped_1_1_1_K{K}",
        title="2D HSQC deconvolution of mixture_1_1_1 (clipped spectra, noise threshold {K}σ): "
              "estimated vs true proportions",
        datasets={
            "FBrCl_benzen": dict(
                mixtures={"mixture_1_1_1": "nominal"},
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, region="mixture_1_1_1, all grid points"),
            "FBrCl_asm": dict(
                mixtures={"mixture_1_1_1": "integrated"},
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, region="mixture_1_1_1, all grid points"),
        }),
    # As 2D_clipped_1_1_1, with FBrCl_benzen plotted against both its nominal ground
    # truth and the per-proton 1D integral estimate. {K} is replaced by the -K option.
    "2D_clipped_1_1_1_gt_compare": dict(
        out="Figures/2D_plots/parity_2D_clipped_1_1_1_K{K}_gt_compare",
        title="2D HSQC deconvolution of mixture_1_1_1 (clipped spectra, noise threshold {K}σ): "
              "estimated vs true proportions",
        nominal_label="hollow: nominal gt (FBrCl_benzen, 1/3 each)",
        datasets={
            "FBrCl_benzen": dict(
                gts=[("mixture_1_1_1", "integrated", "mixture_1_1_1_gt_integrated_1D.csv"),
                     ("mixture_1_1_1", "nominal", "mixture_1_1_1_gt.csv")],
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, region="mixture_1_1_1, all grid points"),
            "FBrCl_asm": dict(
                mixtures={"mixture_1_1_1": "integrated"},
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, region="mixture_1_1_1, all grid points"),
        }),
    # As 2D_clipped_1_1_1_gt_compare, integrated ground truths only. {K} is replaced by
    # the -K option.
    "2D_clipped_1_1_1_integrated": dict(
        out="Figures/2D_plots/parity_2D_clipped_1_1_1_K{K}_integrated",
        title="2D HSQC deconvolution of mixture_1_1_1 (clipped spectra, noise threshold {K}σ): "
              "estimated vs integrated proportions",
        datasets={
            "FBrCl_benzen": dict(
                gts=[("mixture_1_1_1", "integrated", "mixture_1_1_1_gt_integrated_1D.csv")],
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, region="mixture_1_1_1, all grid points"),
            "FBrCl_asm": dict(
                mixtures={"mixture_1_1_1": "integrated"},
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, region="mixture_1_1_1, all grid points"),
        }),
    # FBrCl_asm mixture_10_5_1 against the ground truth Br:Cl:F = 10:4.04:1.
    # NOTE: this ground truth is not confirmed. gt_notes.md records the integrals as
    # F:Br = 10:4.04 (Cl not integrable), which the spectra contradict; the order
    # Br:Cl:F is an assumption pending confirmation with Magda. The plot itself does
    # not say so on purpose (user's request); keep this plot separate from the
    # combined parity plots until the order is confirmed.
    # Columns are noise thresholds; "gt" names the ground-truth file.
    "2D_clipped_asm_10_5_1": dict(
        out="Figures/2D_plots/parity_2D_clipped_FBrCl_asm_mixture_10_5_1",
        title="FBrCl_asm mixture_10_5_1, 2D HSQC deconvolution (clipped spectra): "
              "estimated vs true proportions",
        integrated_text="gt",
        datasets={
            f"noise threshold {k}σ": dict(
                ds="FBrCl_asm", gt="mixture_10_5_1_gt_Br_Cl_F_10_4.04_1.csv",
                mixtures={"mixture_10_5_1": "integrated"},
                pattern=f"Results/{{ds}}/2D_clipped_thr_{k}/T2/grid_{{mix}}/cutting_plane/max_peak_0.0_md_0.1_p_1_{{solver}}_scale_13C_10/grid_{{solver}}.csv",
                min_trash=None, text_loc="upper left", region="all grid points")
            for k in (4, 5, 6)
        }),
    # mixture_10_5_1 of both datasets side by side. The FBrCl_asm ground truth is the
    # unconfirmed Br:Cl:F = 10:4.04:1 reading (see 2D_clipped_asm_10_5_1); the plot
    # does not say so on purpose. {K} is replaced by the -K option.
    "2D_clipped_10_5_1": dict(
        out="Figures/2D_plots/parity_2D_clipped_10_5_1_K{K}",
        title="2D HSQC deconvolution of mixture_10_5_1 (clipped spectra, noise threshold {K}σ): "
              "estimated vs true proportions",
        integrated_text="gt",
        datasets={
            "FBrCl_benzen": dict(
                mixtures={"mixture_10_5_1": "integrated"},
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, text_loc="upper left", region="mixture_10_5_1, all grid points"),
            "FBrCl_asm": dict(
                gts=[("mixture_10_5_1", "integrated", "mixture_10_5_1_gt_Br_Cl_F_10_4.04_1.csv")],
                pattern="Results/{ds}/2D_clipped_thr_{K}/T2/grid_{mix}/cutting_plane/max_peak_0.0_md_0.1_p_1_{solver}_scale_13C_10/grid_{solver}.csv",
                min_trash=None, text_loc="upper left", region="mixture_10_5_1, all grid points"),
        }),
    # Columns are max_peak_fraction settings of one dataset; "ds" names the dataset.
    "2D_clipped_FBr": dict(
        out="Figures/2D_plots/parity_2D_clipped_FBr",
        title="FBr 2D HSQC deconvolution (clipped spectra): estimated vs true proportions",
        datasets={
            f"FBr, max_peak_fraction {mpf}": dict(
                ds="FBr", mixtures={"mixture": "integrated"},
                pattern=f"Results/{{ds}}/2D_clipped/T2/grid_{{mix}}/cutting_plane/max_peak_{mpf}_md_0.1_p_1_{{solver}}_scale_13C_10/grid_{{solver}}.csv",
                min_trash=None, text_loc="upper left", region=f"all grid points, {signal} of the signal")
            for mpf, signal in (("0.01", "87–90%"),)
        }),
}
# Categorical colours validated for all pairs (light surface); decoy components share a neutral grey.
COLORS = {"bromobenzene": "#2a78d6", "chlorobenzene": "#eb6834", "fluorobenzene": "#1baf7a"}
MARKERS = {"bromobenzene": "o", "chlorobenzene": "s", "fluorobenzene": "^"}
DECOY_COLOR = "#8a8984"
REAL = list(COLORS)


def collect(cfg):
    rows = []
    for ds, dcfg in cfg["datasets"].items():
        data_ds = dcfg.get("ds", ds)
        # "gts": optional list of (mixture, gt_kind, gt file) to plot one mixture against
        # several ground truths; otherwise one ground truth per entry of "mixtures".
        entries = dcfg.get("gts") or [(mix, kind, dcfg.get("gt", f"{mix}_gt.csv"))
                                      for mix, kind in dcfg["mixtures"].items()]
        for mixture, gt_kind, gt_file in entries:
            gt = pd.read_csv(f"Data/{data_ds}/{gt_file}").iloc[0]
            comps = list(gt.index)
            for solver in SOLVERS:
                pattern = dcfg["pattern"].format(ds=data_ds, mix=mixture, solver=solver)
                paths = glob(pattern)
                if len(paths) != 1:
                    raise SystemExit(f"expected one result file for {pattern}, found {len(paths)}")
                df = pd.read_csv(paths[0])
                if list(df.columns[2:2 + len(comps)]) != comps:
                    raise SystemExit(f"{paths[0]}: component columns do not match {comps}")
                if dcfg["min_trash"] is not None:
                    df = df[np.minimum(df.experimental_trash_cost, df.theoretical_trash_cost)
                            >= dcfg["min_trash"] - 1e-9]
                w = df[comps].div(df[comps].sum(axis=1), axis=0)
                for comp in comps:
                    rows.append(dict(dataset=ds, mixture=mixture, gt_kind=gt_kind, solver=solver,
                                     component=comp, ground_truth=gt[comp], median=w[comp].median(),
                                     min=w[comp].min(), max=w[comp].max(), grid_points=len(w)))
    return pd.DataFrame(rows)


def plot(df, cfg, out_path):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    datasets = cfg["datasets"]
    fig, axes = plt.subplots(len(SOLVERS), len(datasets), figsize=(5 * len(datasets), 10.4), facecolor=SURFACE)
    lim = min(1.02, 1.08 * max(df["max"].max(), df.ground_truth.max()))

    for r, (solver, solver_label) in enumerate(SOLVERS.items()):
        for col, ds in enumerate(datasets):
            ax = axes[r, col]
            ax.set_facecolor(SURFACE)
            ax.plot([0, lim], [0, lim], color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
            ax.grid(color=GRID, lw=0.6, zorder=0)
            sub = df[(df.solver == solver) & (df.dataset == ds)]
            for _, p in sub.iterrows():
                real = p.component in COLORS
                color = COLORS.get(p.component, DECOY_COLOR)
                nominal = p.gt_kind == "nominal"
                eb = ax.errorbar([p.ground_truth], [p["median"]],
                            yerr=[[p["median"] - p["min"]], [p["max"] - p["median"]]],
                            fmt=MARKERS[p.component] if real else "X", ms=13 if real else 10,
                            mfc=SURFACE if nominal else color, mec=color if nominal else SURFACE,
                            mew=2.5 if nominal else 1.5, color=color, ecolor=color, elinewidth=BAR_WIDTH,
                            capsize=BAR_CAP, capthick=BAR_WIDTH, zorder=3)
                bars_on_top(eb)
            lines = []
            for kind, label in (("integrated", cfg.get("integrated_text", "integrated gt")),
                                ("nominal", cfg.get("nominal_text", "nominal gt"))):
                s = sub[(sub.gt_kind == kind) & sub.component.isin(REAL)]
                if len(s):
                    e = 100 * (s["median"] - s.ground_truth).abs()
                    lines.append(f"{label}: mean |error| {e.mean():.2f} pp, largest {e.max():.2f} pp")
            x, y, ha, va = {"center right": (0.97, 0.5, "right", "center"),
                            "upper left": (0.03, 0.97, "left", "top")}.get(
                datasets[ds].get("text_loc"), (0.97, 0.03, "right", "bottom"))
            ax.text(x, y, "\n".join(lines), transform=ax.transAxes, va=va, ha=ha,
                    color=TEXT, fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID, lw=0.6))
            ax.set_xlim(-0.02, lim)
            ax.set_ylim(-0.02, lim)
            ax.set_aspect("equal")
            ax.set_xlabel("ground truth (molar fraction)")
            ax.set_ylabel(f"estimated fraction, {solver_label}")
            if r == 0:
                ax.set_title(f"{ds}\n{datasets[ds]['region']}", color=TEXT, fontsize=10)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    handles = [plt.Line2D([], [], ls="", marker=MARKERS[c], ms=11, mfc=COLORS[c], mec=SURFACE, label=c)
               for c in REAL]
    handles = [h for h, c in zip(handles, REAL) if c in set(df.component)]
    if not df.component.isin(REAL).all():
        handles.append(plt.Line2D([], [], ls="", marker="X", ms=9, mfc=DECOY_COLOR, mec=SURFACE,
                                  label="decoys (di-, trifluorobenzene; gt 0)"))
    if (df.gt_kind == "nominal").any():
        handles.append(plt.Line2D([], [], ls="", marker="o", ms=11, mfc=SURFACE, mec=TEXT_SECONDARY, mew=2.5,
                                  label=cfg.get("nominal_label",
                                                "hollow: nominal gt (FBrCl_benzen mixture_1_1_1)")))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.962),
               labelcolor=TEXT, fontsize=9)
    fig.suptitle(cfg["title"], color=TEXT, fontsize=12, y=0.99)
    footer = ("Markers: median over the grid points named above each column; bars: min–max over "
              "the same points; dashed line: perfect agreement.")
    if not df.component.isin(REAL).all():
        footer += "\nErrors are over bromo-, chloro- and fluorobenzene only."
    fig.text(0.5, 0.008, footer,
             ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.935))
    if len(datasets) > 2:
        # Equal-aspect panels in a wide figure: tight_layout leaves no room for the
        # top row's x labels.
        fig.subplots_adjust(hspace=0.3)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-dim", choices=list(CONFIGS), required=True, help="which results to plot")
    parser.add_argument("-K", type=int, default=5,
                        help="noise threshold of the clipped spectra, used with -dim 2D_clipped and "
                             "2D_clipped_1_1_1 (default 5)")
    args = parser.parse_args()
    cfg = CONFIGS[args.dim]
    if "{K}" in cfg["out"]:
        cfg = dict(cfg, out=cfg["out"].replace("{K}", str(args.K)), title=cfg["title"].replace("{K}", str(args.K)),
                   datasets={ds: dict(d, pattern=d["pattern"].replace("{K}", str(args.K)))
                             for ds, d in cfg["datasets"].items()})
    csv_path = os.path.join(os.path.dirname(cfg["out"]), "csv", os.path.basename(cfg["out"]) + ".csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df = collect(cfg)
    df.to_csv(csv_path, index=False)
    plot(df, cfg, f"{cfg['out']}.png")
    print(f"written {cfg['out']}.png and {csv_path}")


if __name__ == "__main__":
    main()
