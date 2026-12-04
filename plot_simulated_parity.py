"""Parity plots of the simulated-mixture tests on the clipped 2D spectra.

Two tests, both with components and a simulated mixture (seed 0, proportions in
simulated_gt.csv next to the components folder the mixture was built from):
  - noise: run_grid_with_noise.py, Gaussian noise with sigma = max / SNR added at
    the mixture's points, SNR 100, 75 and 50.
  - Gaussian filter: run_mixture_2D_gaussian_filter.py, the mixture built from
    Gaussian-filtered components (sigma 0.1/0.01 or 0.2/0.02 ppm, 13C/1H),
    deconvolved with the unfiltered ones.

Inputs per dataset:
  - FBrCl_asm, FBrCl_benzen: Data/<ds>/2D_clipped_thr_5 (noise threshold 5 sigma),
    max_peak_fraction 0.
  - FBr: Data/FBr/2D_clipped (clipped only), max_peak_fraction 0.01.

One figure per test condition; rows are solvers, columns datasets. Plotted
estimate: median of the normalised proportions over the trash-cost grid; error
bar: minimum to maximum over the grid. All grid points are used, including
deconv points stopped by the cutting-plane iteration limit (FBrCl_benzen); there
deconv agrees with constrained, which converged everywhere, to within 0.06
percentage points. deconv and constrained agree on these grids, so constrained
is not plotted. The FBr Gaussian-filter tests were run with constrained and
magnetstein only; their deconv panels show constrained, labelled as such. A panel
whose grid is missing or incomplete is marked as such.

Per dataset and test, <OUT>_<dataset>_noise.png and <OUT>_<dataset>_gaussian_filter.png
show the estimated fraction of each component at every grid point, one zoomed
panel per component (FBr: bromobenzene only, fluorobenzene being 1 - bromobenzene).

Usage:
  python plot_simulated_parity.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_terpenes_parity import SURFACE, TEXT, TEXT_SECONDARY, GRID, BAR_WIDTH, BAR_CAP, bars_on_top

OUT = "Figures/2D_plots/simulated_clipped"
GRID_SIZE = 400
# Noise model of the noise grids (run_grid_with_noise_clipped.sh): negative intensities clipped to 0.
NOISE = "clip"
SOLVERS = {"deconv": "deconv (≈ constrained)", "magnetstein": "magnetstein"}
DATASETS = {
    "FBrCl_asm": dict(clip="clipped_thr_5", mpf="0.0"),
    "FBrCl_benzen": dict(clip="clipped_thr_5", mpf="0.0"),
    "FBr": dict(clip="clipped", mpf="0.01"),
}
CONDITIONS = {
    "noise_snr_100": ("noise", "100"),
    "noise_snr_75": ("noise", "75"),
    "noise_snr_50": ("noise", "50"),
    "gaussian_filter_0.1_0.01": ("filter", "0.1_0.01"),
    "gaussian_filter_0.2_0.02": ("filter", "0.2_0.02"),
}
# Solvers not run for a (test, dataset), mapped to the solver plotted in their place.
NOT_RUN = {("filter", "FBr"): {"deconv": "constrained"}}
# Categorical slots 1-5 of the reference palette in fixed order; marker shape is the
# secondary encoding.
COLORS = {"bromobenzene": "#2a78d6", "chlorobenzene": "#eb6834", "fluorobenzene": "#1baf7a",
          "difluorobenzene": "#eda100", "trifluorobenzene": "#e87ba4"}
MARKERS = {"bromobenzene": "o", "chlorobenzene": "s", "fluorobenzene": "^",
           "difluorobenzene": "D", "trifluorobenzene": "v"}


def paths(ds, kind, value, solver):
    clip, mpf = DATASETS[ds]["clip"], DATASETS[ds]["mpf"]
    if kind == "noise":
        res = (f"Results/{ds}/2D_{clip}/T2/grid_gaussian_noise_mixture/cutting_plane/"
               f"snr_{value}_max_peak_{mpf}_md_0.1_p_1_noise_{NOISE}_{solver}/"
               f"grid_gaussian_noise_mixture_{value}_{solver}.csv")
        gt = f"Data/{ds}/2D_{clip}/simulated_gt.csv"
    else:
        res = (f"Results/{ds}/2D_gaussian_filter_{value}_{clip}/T2/gaussian_filter_mixture/cutting_plane/"
               f"max_peak_{mpf}_md_0.1_p_1_{solver}/gaussian_filter_mixture_{solver}.csv")
        gt = f"Data/{ds}/2D_gaussian_filter_{value}_{clip}/simulated_gt.csv"
    return res, gt


def collect():
    rows, status = [], {}
    for cond, (kind, value) in CONDITIONS.items():
        for ds in DATASETS:
            for solver in SOLVERS:
                res, gt_path = paths(ds, kind, value, solver)
                if solver in NOT_RUN.get((kind, ds), ()):
                    res = paths(ds, kind, value, NOT_RUN[kind, ds][solver])[0]
                n = len(pd.read_csv(res)) if os.path.exists(res) else 0
                status[cond, ds, solver] = n
                if n < GRID_SIZE:
                    continue
                gt = pd.read_csv(gt_path).iloc[0]
                comps = list(gt.index)
                df = pd.read_csv(res)
                w = df[comps].div(df[comps].sum(axis=1), axis=0)
                for comp in comps:
                    rows.append(dict(condition=cond, dataset=ds, solver=solver, component=comp,
                                     ground_truth=gt[comp], median=w[comp].median(), min=w[comp].min(),
                                     max=w[comp].max(), grid_points=n,
                                     converged=float(df.success.astype(bool).mean())))
    return pd.DataFrame(rows), status


def plot(df, status, cond, out_path):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    fig, axes = plt.subplots(len(SOLVERS), len(DATASETS), figsize=(14, 9.6), facecolor=SURFACE)
    sub_all = df[df.condition == cond] if len(df) else df
    kind = CONDITIONS[cond][0]
    lim = 0.8 if not len(sub_all) else min(1.02, 1.1 * max(sub_all["max"].max(), sub_all.ground_truth.max()))

    for r, (solver, solver_label) in enumerate(SOLVERS.items()):
        for col, ds in enumerate(DATASETS):
            ax = axes[r, col]
            ax.set_facecolor(SURFACE)
            ax.plot([0, lim], [0, lim], color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
            ax.grid(color=GRID, lw=0.6, zorder=0)
            sub = sub_all[(sub_all.dataset == ds) & (sub_all.solver == solver)] if len(sub_all) else sub_all
            if len(sub):
                for _, p in sub.iterrows():
                    eb = ax.errorbar([p.ground_truth], [p["median"]],
                                yerr=[[p["median"] - p["min"]], [p["max"] - p["median"]]],
                                fmt=MARKERS[p.component], ms=12, color=COLORS[p.component],
                                mec=SURFACE, mew=1.5, ecolor=COLORS[p.component], elinewidth=BAR_WIDTH,
                                capsize=BAR_CAP, capthick=BAR_WIDTH, zorder=3)
                    bars_on_top(eb)
                e = 100 * (sub["median"] - sub.ground_truth).abs()
                text = f"mean |error| {e.mean():.2f} pp\nlargest {e.max():.2f} pp"
                substitute = NOT_RUN.get((kind, ds), {}).get(solver)
                if substitute:
                    text += f"\n{substitute} ({solver} not run)"
                conv = sub.converged.iloc[0]
                if conv < 1:
                    text += f"\n{100 * conv:.0f}% of grid points converged"
                ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", color=TEXT,
                        fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID, lw=0.6))
            else:
                n = status[cond, ds, solver]
                msg = "no results yet" if n == 0 else f"incomplete: {n} of {GRID_SIZE} grid points"
                ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center",
                        color=TEXT_SECONDARY, fontsize=10, zorder=4,
                        bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=GRID, lw=0.6))
            ax.set_xlim(-0.02, lim)
            ax.set_ylim(-0.02, lim)
            ax.set_aspect("equal")
            ax.set_xlabel("simulated proportion")
            ax.set_ylabel(f"estimated fraction, {solver_label}")
            if r == 0:
                d = DATASETS[ds]
                inputs = "2D_clipped_thr_5" if d["clip"] != "clipped" else "2D_clipped"
                ax.set_title(f"{ds}\n{inputs}, max_peak_fraction {d['mpf']}", color=TEXT, fontsize=10)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

    handles = [plt.Line2D([], [], ls="", marker=MARKERS[c], ms=10, mfc=COLORS[c], mec=SURFACE, label=c)
               for c in COLORS]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.95),
               labelcolor=TEXT, fontsize=9)
    kind, value = CONDITIONS[cond]
    what = (f"simulated mixture with Gaussian noise, SNR {value}" if kind == "noise" else
            f"simulated mixture of Gaussian-filtered components (σ {value.replace('_', ' / ')} ppm, 13C / 1H)")
    fig.suptitle(f"Clipped 2D HSQC spectra, {what}: estimated vs simulated proportions",
                 color=TEXT, fontsize=12, y=0.985)
    fig.text(0.5, 0.008, "Markers: median over the trash-cost grid; bars: min–max over the grid; "
             "dashed line: perfect agreement. Errors are over all components of the dataset.",
             ha="center", va="bottom", color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# Solvers of the per-dataset strip figures, in plotting order, with their colours.
STRIP_SOLVERS = {"deconv": "#1baf7a", "constrained": "#2a78d6", "magnetstein": "#eb6834"}


def plot_strips(ds, kind, out_path):
    """One dataset and one test (kind "noise" or "filter"): the estimated fraction
    of each component at every grid point of every run, grouped by test condition.

    One panel per component, each with its own zoomed y axis. A two-component
    dataset (FBr) gets only the first component's panel, the other fraction
    being its complement. Solvers without a complete grid (deconv on the FBr
    filter tests) are left out.
    """
    conds = [c for c, (k, _) in CONDITIONS.items() if k == kind]
    groups = []
    for cond in conds:
        value = CONDITIONS[cond][1]
        for solver in STRIP_SOLVERS:
            res, gt_path = paths(ds, kind, value, solver)
            if not os.path.exists(res) or len(pd.read_csv(res)) < GRID_SIZE:
                continue
            df = pd.read_csv(res)
            gt = pd.read_csv(gt_path).iloc[0]
            comps = list(gt.index)
            w = df[comps].div(df[comps].sum(axis=1), axis=0)
            groups.append(dict(cond=cond, value=value, solver=solver, w=w, gt=gt,
                               converged=float(df.success.astype(bool).mean())))
    if not groups:
        return False
    comps = list(groups[0]["gt"].index)
    shown = comps[:1] if len(comps) == 2 else comps

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY})
    width = max(10, 1.4 * len(groups) + 1.5)
    fig, axes = plt.subplots(len(shown), 1, figsize=(width, 1.2 + 4.2 * len(shown)), facecolor=SURFACE,
                             squeeze=False)
    # A gap between test conditions.
    xs = [i + 0.6 * conds.index(g["cond"]) for i, g in enumerate(groups)]
    rng = np.random.default_rng(0)
    for ax, comp in zip(axes[:, 0], shown):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        truth = groups[0]["gt"][comp]
        ax.axhline(truth, color=TEXT_SECONDARY, lw=1, ls="--", zorder=1)
        lo = min(min(g["w"][comp].min() for g in groups), truth)
        hi = max(max(g["w"][comp].max() for g in groups), truth)
        pad = 0.08 * max(hi - lo, 1e-4)
        for x, g in zip(xs, groups):
            y = g["w"][comp].to_numpy()
            ax.scatter(x + rng.uniform(-0.25, 0.25, len(y)), y, s=9, color=STRIP_SOLVERS[g["solver"]],
                       alpha=0.35, lw=0, zorder=2)
            med = np.median(y)
            ax.plot([x - 0.32, x + 0.32], [med, med], color=TEXT, lw=2, zorder=3)
            err = 100 * (med - g["gt"][comp])
            text = f"median {med:.3f}\n{'−' if err < 0 else '+'}{abs(err):.2f} pp"
            if g["converged"] < 1:
                text += f"\n{100 * g['converged']:.0f}% conv."
            ax.text(x, y.max() + 0.25 * pad, text, va="bottom", ha="center", color=TEXT, fontsize=8)
        ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
        ax.set_ylim(lo - pad, hi + (4.5 if any(g["converged"] < 1 for g in groups) else 3) * pad)
        ax.set_ylabel(f"estimated {comp} fraction")
        ax.set_title(f"{comp}, simulated proportion {truth:.3f}", color=TEXT, fontsize=10, loc="left")
        ax.set_xticks(xs, [f"{g['solver']}\n" + (f"SNR {g['value']}" if kind == "noise" else
                                                  f"σ {g['value'].replace('_', ' / ')}")
                           for g in groups])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    present = [s for s in STRIP_SOLVERS if any(g["solver"] == s for g in groups)]
    handles = [plt.Line2D([], [], ls="", marker="o", ms=6, mfc=STRIP_SOLVERS[s], mec=STRIP_SOLVERS[s],
                          alpha=0.6, label=s) for s in present]
    handles.append(plt.Line2D([], [], color=TEXT, lw=2, label="median over the grid"))
    handles.append(plt.Line2D([], [], color=TEXT_SECONDARY, lw=1, ls="--", label="simulated proportion"))
    h = fig.get_figheight()
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 1 - 0.6 / h))
    d = DATASETS[ds]
    inputs = "2D_clipped_thr_5" if d["clip"] != "clipped" else "2D_clipped"
    what = ("simulated mixture with Gaussian noise (sigma = max / SNR)" if kind == "noise" else
            "Gaussian-filtered simulated mixture, deconvolved with unfiltered components")
    fig.suptitle(f"{ds}, {inputs}, max_peak_fraction {d['mpf']}\n{what}", color=TEXT, fontsize=11,
                 y=1 - 0.12 / fig.get_figheight())
    notes = [f"Dots: the {GRID_SIZE} trash-cost grid points of each run."]
    if len(comps) == 2:
        notes.append(f"{comps[1].capitalize()} fraction = 1 − {comps[0]}.")
    if kind == "filter":
        notes.append("σ: filter width in ppm, 13C / 1H.")
    if "deconv" not in present:
        notes.append("deconv was not run on these tests.")
    if any(g["converged"] < 1 for g in groups):
        notes.append("conv.: share of grid points that converged (all points are plotted).")
    fig.text(0.5, 0.01 / len(shown), " ".join(notes), ha="center", va="bottom", color=TEXT_SECONDARY,
             fontsize=8.5)
    fig.tight_layout(rect=(0, 0.35 / h, 1, 1 - 0.85 / h))
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return True


def main():
    csv_path = os.path.join(os.path.dirname(OUT), "csv", os.path.basename(OUT) + ".csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df, status = collect()
    df.to_csv(csv_path, index=False)
    for cond in CONDITIONS:
        plot(df, status, cond, f"{OUT}_{cond}.png")
    for ds in DATASETS:
        for kind, name in (("noise", "noise"), ("filter", "gaussian_filter")):
            if plot_strips(ds, kind, f"{OUT}_{ds}_{name}.png"):
                print(f"written {OUT}_{ds}_{name}.png")
    missing = {k: n for k, n in status.items() if n < GRID_SIZE}
    print(f"written {OUT}_<condition>.png ({len(CONDITIONS)} figures) and {csv_path}")
    for (cond, ds, solver), n in missing.items():
        print(f"  not plotted: {cond} {ds} {solver} ({n} of {GRID_SIZE} grid points)")


if __name__ == "__main__":
    main()
