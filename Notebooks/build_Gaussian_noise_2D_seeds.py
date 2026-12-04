"""Generate Gaussian_noise_2D_seeds.ipynb (SNR sweep over simulated mixture seeds, FBrCl_asm).

The notebook is written next to this script, without outputs. Run it afterwards from the
Notebooks folder, e.g.

    python Notebooks/build_Gaussian_noise_2D_seeds.py
    cd Notebooks && jupyter nbconvert --to notebook --execute --inplace Gaussian_noise_2D_seeds.ipynb

Regenerating overwrites any manual edits to the notebook.
"""
import os

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Gaussian noise in 2D mixtures — mixture seeds (FBrCl_asm)

SNR sweep (`mixture_2D_with_noise.py`, `optimize_cutting_plane`) on simulated FBrCl_asm mixtures with
different proportions: mixture seed 0 (`simulated_gt.csv`, the earlier runs) and seeds 1–4
(`simulated_gt_{seed}.csv`, `mixture_2D_with_noise_fbrcl_asm_seeds.sh`). Every seed is run on three preprocessings
of the components:

| preprocessing | data | `max_peak_fraction` |
|---|---|---|
| min baseline | `Data/FBrCl_asm/2D_baseline_correction_min` | 0.1 |
| median baseline | `Data/FBrCl_asm/2D_baseline_median` | 0.1 |
| clipped, thr 5 | `Data/FBrCl_asm/2D_clipped_thr_5` | 0.0 |

Common settings: trash costs `etc = thtc = 0.05`, `max_distance = 0.1`, p = 1, no position scaling, noise seed 0,
clipped noise (negative noisy intensities set to 0), σ = max intensity of the mixture / SNR, SNR 2, 5, 10, …, 100.
The mixture is built from the filtered components weighted by the ground truth of the seed; the ground truth of a seed
is the same for the three preprocessings.

Error is the L1 distance between estimated and true proportions, `Σ|ŵ − w|` (0 = exact, 2 = disjoint).
Markers drawn hollow are runs that stopped on `max_iter` (`success=False`); italics in the component tables likewise.
""")

code(r"""
import os

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from IPython.display import display
""")

md("### Functions")

code(r'''
SOLVER_COLORS = {"deconv": "#2a78d6", "constrained": "#eb6834", "magnetstein": "#1baf7a"}
SOLVER_MARKERS = {"deconv": "o", "constrained": "s", "magnetstein": "^"}
# constrained and magnetstein often coincide; drawing the earlier solver larger keeps both visible
SOLVER_SIZES = {"deconv": (11, 4), "constrained": (7, 2), "magnetstein": (6, 1.5)}
SEED_COLORS = ["#52514e", "#2a78d6", "#eb6834", "#1baf7a", "#8f5bd6", "#c99a1e", "#e34948"]
PREP_LINESTYLES = ["-", "--", ":", "-."]
TRUE_COLOR = "#52514e"
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "error_blue",
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
)
PARITY_STYLE = {
    # component: (colour, marker, size)
    "bromobenzene": ("#2a78d6", "o", 9),
    "chlorobenzene": ("#eb6834", "s", 8),
    "fluorobenzene": ("#1baf7a", "^", 8.5),
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#8a8984",
    "axes.labelcolor": "#0b0b0b",
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e5e0",
    "grid.linewidth": 0.8,
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "legend.frameon": False,
    "savefig.bbox": "tight",
})


def _save(fig, dirpath, filename, dpi):
    os.makedirs(dirpath, exist_ok=True)
    fig.savefig(f"{dirpath}/{filename}", dpi=dpi)


def _seed_color(seed):
    return SEED_COLORS[seed % len(SEED_COLORS)]


# ---------------------------------------------------------------- loading

def run_folder(dataset, folder, max_peak, md, etc, thtc, p, noise, solver, seed, noise_seed=0,
               method_dir="T2/gaussian_noise_mixture/cutting_plane"):
    """Results folder written by mixture_2D_with_noise.py (no position scaling, no -file_mixture)."""
    name = (f"max_peak_{max_peak}_md_{md}_etc_{etc}_thtc_{thtc}_p_{p}_noise_{noise}_{solver}"
            f"{f'_seed_{seed}' if seed != 0 else ''}"
            f"{f'_noise_seed_{noise_seed}' if noise_seed != 0 else ''}")
    return f"../Results/{dataset}/{folder}/{method_dir}/{name}"


def gt_file(dataset, folder, seed):
    """Ground truth of a mixture seed, next to the components: simulated_gt.csv or simulated_gt_{seed}.csv."""
    name = "simulated_gt.csv" if seed == 0 else f"simulated_gt_{seed}.csv"
    return f"../Data/{dataset}/{folder}/{name}"


def load_seed_sweeps(dataset, preps, seeds, solvers, md, etc, thtc, p, noise, noise_seed=0):
    """Long table of SNR-sweep results, one row per (preprocessing, seed, solver, SNR).

    preps: label -> (data folder, max_peak_fraction). Columns: estimated proportions, `gt_<component>`,
    L1 `error`, `success`, cutting-plane `gap`. The ground truth of every seed (rows) is kept in
    `attrs["ground_truth"]`; it must be the same for all preprocessings. Missing runs are listed in
    `attrs["missing"]`.
    """
    rows, gts, missing = [], {}, []
    for label, (folder, max_peak) in preps.items():
        for seed in seeds:
            gt = pd.read_csv(gt_file(dataset, folder, seed)).loc[0]
            if seed not in gts:
                gts[seed] = gt
            elif not np.allclose(gts[seed].to_numpy(float), gt[gts[seed].index].to_numpy(float)):
                raise ValueError(f"seed {seed}: ground truth of {label} differs from the other preprocessings")
            comps = gt.index.to_list()
            for solver in solvers:
                path = (f"{run_folder(dataset, folder, max_peak, md, etc, thtc, p, noise, solver, seed, noise_seed)}"
                        f"/gaussian_noise_mixture_{solver}.csv")
                if not os.path.exists(path) or os.path.getsize(path) == 0:
                    missing.append((label, seed, solver))
                    continue
                df = pd.read_csv(path)
                if df.empty:
                    missing.append((label, seed, solver))
                    continue
                df["error"] = sum((df[c] - gt[c]).abs() for c in comps)
                df["gap"] = df["message"].str.extract(r"gap=([0-9.eE+-]+)")[0].astype(float)
                df = df.assign(preprocessing=label, seed=seed, solver=solver,
                               **{f"gt_{c}": gt[c] for c in comps})
                rows.append(df)
    if not rows:
        raise FileNotFoundError(f"no SNR-sweep results for {dataset}")
    table = pd.concat(rows, ignore_index=True)
    table["preprocessing"] = pd.Categorical(table["preprocessing"], categories=list(preps), ordered=True)
    table["success"] = table["success"].astype(bool)
    # a dict, not a DataFrame: pandas compares attrs when concatenating slices of the table
    table.attrs["ground_truth"] = {seed: gt.to_dict() for seed, gt in gts.items()}
    table.attrs["missing"] = missing
    return table


def ground_truth(sweeps):
    """True proportions, rows = mixture seed, columns = component."""
    return pd.DataFrame.from_dict(sweeps.attrs["ground_truth"], orient="index").rename_axis("seed")


def _components(sweeps):
    return ground_truth(sweeps).columns.to_list()


def _labels(values):
    return list(dict.fromkeys(values))


def _plot_markers(ax, df, y, color, marker, ms):
    ok = df["success"].astype(bool)
    ax.plot(df.loc[ok, "snr"], df.loc[ok, y], lw=0, marker=marker, ms=ms, color=color, mec="white", mew=0.8, zorder=3)
    ax.plot(df.loc[~ok, "snr"], df.loc[~ok, y], lw=0, marker=marker, ms=ms, mfc="white", mec=color, mew=1.5, zorder=3)


def _snr_axis(ax, snrs):
    ax.set_xticks([s for s in snrs if s == min(snrs) or s % 20 == 0])
    ax.set_xlabel("SNR (max intensity / noise σ)")


_NOT_CONVERGED = Line2D([], [], color="#52514e", marker="o", lw=0, ms=6, mfc="white", label="not converged (max_iter)")


# ---------------------------------------------------------------- line plots

def plot_error_per_seed(sweeps, dataset_name, logy=True, save_dir=None, dpi=300):
    """L1 error vs SNR: rows = solver, columns = preprocessing, one line per mixture seed, black = mean over seeds."""
    solvers, preps = _labels(sweeps["solver"]), list(sweeps["preprocessing"].cat.categories)
    seeds = sorted(sweeps["seed"].unique())
    snrs = sorted(sweeps["snr"].unique())
    fig, axes = plt.subplots(len(solvers), len(preps), figsize=(4.4 * len(preps) + 2.2, 3.4 * len(solvers)),
                             sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    for i, solver in enumerate(solvers):
        for j, prep in enumerate(preps):
            ax = axes[i, j]
            sub = sweeps[(sweeps["solver"] == solver) & (sweeps["preprocessing"] == prep)]
            for seed in seeds:
                s = sub[sub["seed"] == seed].sort_values("snr")
                if s.empty:
                    continue
                ax.plot(s["snr"], s["error"], color=_seed_color(seed), lw=1.3, alpha=0.85, zorder=2)
                _plot_markers(ax, s, "error", _seed_color(seed), SOLVER_MARKERS[solver], 4)
            mean = sub.groupby("snr")["error"].mean()
            ax.plot(mean.index, mean.to_numpy(), color="#0b0b0b", lw=2.4, zorder=4)
            if logy:
                ax.set_yscale("log")
            if i == 0:
                ax.set_title(prep)
            if j == 0:
                ax.set_ylabel(f"{solver}\nL1 error  Σ|ŵ − w|")
            if i == len(solvers) - 1:
                _snr_axis(ax, snrs)
    handles = [Line2D([], [], color=_seed_color(s), lw=1.5, label=f"seed {s}") for s in seeds]
    handles += [Line2D([], [], color="#0b0b0b", lw=2.4, label="mean over seeds"), _NOT_CONVERGED]
    axes[0, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{dataset_name} — L1 error vs SNR per mixture seed", fontsize=13)
    if save_dir:
        _save(fig, save_dir, "error_vs_snr_per_seed.png", dpi)
    plt.show()


def plot_error_spread(sweeps, dataset_name, logy=True, save_dir=None, dpi=300):
    """L1 error vs SNR, one panel per preprocessing: mean over seeds (line), min–max over seeds (band), per solver."""
    solvers, preps = _labels(sweeps["solver"]), list(sweeps["preprocessing"].cat.categories)
    snrs = sorted(sweeps["snr"].unique())
    fig, axes = plt.subplots(1, len(preps), figsize=(4.6 * len(preps) + 2.2, 4), sharey=True,
                             squeeze=False, constrained_layout=True)
    for ax, prep in zip(axes[0], preps):
        for solver in solvers:
            s = sweeps[(sweeps["solver"] == solver) & (sweeps["preprocessing"] == prep)]
            if s.empty:
                continue
            g = s.groupby("snr")["error"].agg(["mean", "min", "max"])
            ms, lw = SOLVER_SIZES.get(solver, (7, 2))
            ax.fill_between(g.index, g["min"], g["max"], color=SOLVER_COLORS[solver], alpha=0.15, lw=0, zorder=1)
            ax.plot(g.index, g["mean"], color=SOLVER_COLORS[solver], lw=lw, marker=SOLVER_MARKERS[solver],
                    ms=ms * 0.8, mec="white", mew=0.8, zorder=2)
        if logy:
            ax.set_yscale("log")
        ax.set_title(prep)
        _snr_axis(ax, snrs)
    axes[0, 0].set_ylabel("L1 error  Σ|ŵ − w|" + ("  (log scale)" if logy else ""))
    seeds = sorted(sweeps["seed"].unique())
    handles = [Line2D([], [], color=SOLVER_COLORS[s], marker=SOLVER_MARKERS[s], lw=2, ms=7, label=f"{s}: mean")
               for s in solvers]
    handles += [plt.Rectangle((0, 0), 1, 1, color="#52514e", alpha=0.2, label="min–max over seeds")]
    axes[0, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{dataset_name} — L1 error vs SNR over mixture seeds {', '.join(map(str, seeds))}", fontsize=13)
    if save_dir:
        _save(fig, save_dir, "error_vs_snr_seed_spread.png", dpi)
    plt.show()


def plot_preprocessing_mean(sweeps, dataset_name, logy=True, save_dir=None, dpi=300):
    """Mean L1 error over seeds vs SNR: colour = solver, line style = preprocessing."""
    solvers, preps = _labels(sweeps["solver"]), list(sweeps["preprocessing"].cat.categories)
    fig, ax = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    for k, prep in enumerate(preps):
        for solver in solvers:
            s = sweeps[(sweeps["solver"] == solver) & (sweeps["preprocessing"] == prep)]
            if s.empty:
                continue
            g = s.groupby("snr")["error"].mean()
            ms, lw = SOLVER_SIZES.get(solver, (7, 2))
            ax.plot(g.index, g.to_numpy(), color=SOLVER_COLORS[solver], lw=lw, ls=PREP_LINESTYLES[k % 4],
                    marker=SOLVER_MARKERS[solver], ms=ms * 0.7, mec="white", mew=0.8)
    if logy:
        ax.set_yscale("log")
    _snr_axis(ax, sorted(sweeps["snr"].unique()))
    ax.set_ylabel("mean L1 error over seeds" + ("  (log scale)" if logy else ""))
    handles = [Line2D([], [], color=SOLVER_COLORS[s], marker=SOLVER_MARKERS[s], lw=2, ms=7, label=s) for s in solvers]
    handles += [Line2D([], [], color="#52514e", lw=2, ls=PREP_LINESTYLES[k % 4], label=p) for k, p in enumerate(preps)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"{dataset_name} — mean L1 error over mixture seeds, by preprocessing")
    if save_dir:
        _save(fig, save_dir, "mean_error_vs_snr_preprocessings.png", dpi)
    plt.show()


def plot_components_per_seed(sweeps, prep, dataset_name, save_dir=None, dpi=300):
    """Estimated proportion vs SNR for one preprocessing: rows = seed, columns = component, dashed = true value."""
    sub = sweeps[sweeps["preprocessing"] == prep]
    if sub.empty:
        print(f"{prep}: no results")
        return
    gt = ground_truth(sweeps)
    comps, solvers = _components(sweeps), _labels(sub["solver"])
    seeds = sorted(sub["seed"].unique())
    snrs = sorted(sub["snr"].unique())
    fig, axes = plt.subplots(len(seeds), len(comps), figsize=(3.9 * len(comps) + 2.2, 2.4 * len(seeds)),
                             sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    for i, seed in enumerate(seeds):
        for j, comp in enumerate(comps):
            ax = axes[i, j]
            ax.axhline(gt.loc[seed, comp], color=TRUE_COLOR, ls="--", lw=1.5, zorder=1)
            for solver in solvers:
                s = sub[(sub["seed"] == seed) & (sub["solver"] == solver)].sort_values("snr")
                ms, lw = SOLVER_SIZES.get(solver, (7, 2))
                ax.plot(s["snr"], s[comp], color=SOLVER_COLORS[solver], lw=lw, alpha=0.9, zorder=2)
                _plot_markers(ax, s, comp, SOLVER_COLORS[solver], SOLVER_MARKERS[solver], ms * 0.6)
            ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(comp, fontsize=11)
            if j == 0:
                ax.set_ylabel(f"seed {seed}\nproportion")
            if i == len(seeds) - 1:
                _snr_axis(ax, snrs)
    handles = [Line2D([], [], color=SOLVER_COLORS[s], marker=SOLVER_MARKERS[s], lw=2, ms=7, label=s) for s in solvers]
    handles += [Line2D([], [], color=TRUE_COLOR, ls="--", lw=1.5, label="true proportion"), _NOT_CONVERGED]
    axes[0, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(f"{dataset_name}, {prep} — estimated proportions vs SNR per mixture seed", fontsize=13)
    if save_dir:
        _save(fig, save_dir, f"components_vs_snr_{prep.replace(' ', '_').replace(',', '')}.png", dpi)
    plt.show()


def plot_parity_seeds(sweeps, solver, snrs, dataset_name, save_dir=None, dpi=300):
    """Estimated vs true proportion, one point per (seed, component): rows = preprocessing, columns = SNR."""
    sub_solver = sweeps[sweeps["solver"] == solver]
    if sub_solver.empty:
        print(f"{solver}: no results")
        return
    comps = _components(sweeps)
    preps = list(sweeps["preprocessing"].cat.categories)
    fig, axes = plt.subplots(len(preps), len(snrs), figsize=(3.1 * len(snrs) + 0.4, 3.2 * len(preps) + 0.9),
                             squeeze=False, constrained_layout=True)
    lim = 1.05 * max(sub_solver[comps].to_numpy().max(), ground_truth(sweeps).to_numpy().max())
    for r, prep in enumerate(preps):
        for c, snr in enumerate(snrs):
            ax = axes[r, c]
            ax.set_xlim(-0.01 * lim, lim)
            ax.set_ylim(-0.01 * lim, lim)
            ax.set_aspect("equal")
            if r == 0:
                ax.set_title(f"SNR {snr}")
            if r == len(preps) - 1:
                ax.set_xlabel("true proportion")
            if c == 0:
                ax.set_ylabel(f"{prep}\nestimated proportion")
            sub = sub_solver[(sub_solver["preprocessing"] == prep) & (sub_solver["snr"] == snr)]
            if sub.empty:
                ax.text(0.5, 0.5, "no results", transform=ax.transAxes, ha="center", va="center")
                continue
            ax.plot([0, lim], [0, lim], color="#8a8984", lw=1, ls="--", zorder=1)
            devs = []
            for comp in comps:
                color, marker, size = PARITY_STYLE.get(comp, ("#52514e", "o", 8))
                ok = sub["success"]
                ax.plot(sub.loc[ok, f"gt_{comp}"], sub.loc[ok, comp], ls="", marker=marker, ms=size * 0.8,
                        color=color, mec="white", mew=0.8, zorder=3)
                ax.plot(sub.loc[~ok, f"gt_{comp}"], sub.loc[~ok, comp], ls="", marker=marker, ms=size * 0.8,
                        mfc="white", mec=color, mew=1.5, zorder=3)
                devs.append(100 * (sub[comp] - sub[f"gt_{comp}"]).abs())
            dev = pd.concat(devs)
            ax.text(0.04, 0.96, f"mean |error| {dev.mean():.2f} pp\nlargest {dev.max():.2f} pp",
                    transform=ax.transAxes, va="top", ha="left", fontsize=9)
    handles = [Line2D([], [], ls="", marker=PARITY_STYLE.get(c, ("#52514e", "o", 8))[1], ms=8,
                      mfc=PARITY_STYLE.get(c, ("#52514e", "o", 8))[0], mec="white", label=c) for c in comps]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    seeds = sorted(sub_solver["seed"].unique())
    fig.suptitle(f"{dataset_name} — {solver}: estimated vs true proportion, one point per component and mixture "
                 f"seed ({', '.join(map(str, seeds))})\ndashed: perfect agreement")
    if save_dir:
        _save(fig, save_dir, f"parity_seeds_{solver}.png", dpi)
    plt.show()


# ---------------------------------------------------------------- tables

def error_table(sweeps, snrs=None):
    """L1 error, rows (solver, seed, preprocessing), columns SNR."""
    df = sweeps if snrs is None else sweeps[sweeps["snr"].isin(snrs)]
    table = df.pivot_table(index=["solver", "seed", "preprocessing"], columns="snr", values="error", observed=True)
    table.columns.name = "SNR"
    return table.reindex(_labels(sweeps["solver"]), level="solver")


def show_error_table(table, best_within=("solver", "seed"), caption=None):
    """Shading by value; bold = lowest error within each `best_within` group at every SNR."""
    is_best = table.eq(table.groupby(level=list(best_within)).transform("min"))
    style = (table.style
             .format("{:.4f}")
             .background_gradient(cmap=ERROR_CMAP, axis=None, vmin=0)
             .apply(lambda _: is_best.map(lambda b: "font-weight: bold" if b else ""), axis=None))
    display(style.set_caption(caption) if caption else style)


def seed_summary_table(sweeps, snrs=None):
    """Mean, standard deviation and maximum of the L1 error over seeds; rows (preprocessing, solver, statistic)."""
    df = sweeps if snrs is None else sweeps[sweeps["snr"].isin(snrs)]
    g = df.groupby(["preprocessing", "solver", "snr"], observed=True)["error"].agg(["mean", "std", "max"])
    table = g.stack().unstack("snr")
    table.index.names = ["preprocessing", "solver", "over seeds"]
    table.columns.name = "SNR"
    return table.reindex(_labels(sweeps["solver"]), level="solver")


def show_value_table(table, fmt="{:.4f}", caption=None):
    style = table.style.format(fmt).background_gradient(cmap=ERROR_CMAP, axis=None, vmin=0)
    display(style.set_caption(caption) if caption else style)


def component_error_table(sweeps, snrs):
    """Mean |estimate − true| over seeds in percentage points; rows (preprocessing, solver, component), columns SNR."""
    comps = _components(sweeps)
    df = sweeps[sweeps["snr"].isin(snrs)]
    long = pd.concat([df[["preprocessing", "solver", "snr"]].assign(component=c, dev=100 * (df[c] - df[f"gt_{c}"]).abs())
                      for c in comps])
    table = long.pivot_table(index=["preprocessing", "solver", "component"], columns="snr", values="dev",
                             aggfunc="mean", observed=True)
    table.columns.name = "SNR"
    return table.reindex(_labels(sweeps["solver"]), level="solver")


def seed_component_table(sweeps, seed, snrs, figure_dir=None):
    """Rows (solver, component); columns: ground truth of the seed, then (preprocessing, SNR)."""
    gt = ground_truth(sweeps).loc[seed]
    comps = gt.index.to_list()
    sub = sweeps[(sweeps["seed"] == seed) & sweeps["snr"].isin(snrs)]
    columns = pd.MultiIndex.from_tuples([("", "ground truth")] + [
        (prep, snr) for prep in sweeps["preprocessing"].cat.categories
        for snr in sorted(sub.loc[sub["preprocessing"] == prep, "snr"].unique())])
    blocks, flags = [], []
    for solver in _labels(sweeps["solver"]):
        s = sub[sub["solver"] == solver]
        if s.empty:
            continue
        values = pd.DataFrame(index=comps, columns=columns, dtype=float)
        ok = pd.DataFrame(True, index=comps, columns=columns)
        values[("", "ground truth")] = gt[comps]
        for _, row in s.iterrows():
            values[(row["preprocessing"], row["snr"])] = row[comps].astype(float).to_numpy()
            ok[(row["preprocessing"], row["snr"])] = bool(row["success"])
        index = pd.MultiIndex.from_product([[solver], comps])
        values.index, ok.index = index, index
        blocks.append(values)
        flags.append(ok)
    table = pd.concat(blocks)
    table.index.names = ["solver", "component"]
    table.columns.names = ["", "SNR"]
    table.attrs["converged"] = pd.concat(flags).set_axis(table.columns, axis=1)
    table.attrs["figure_dir"] = figure_dir
    table.attrs["seed"] = seed
    return table


def show_component_table(table, caption=None, save=False, dpi=300):
    """Cells shaded by |estimate − ground truth|, non-converged estimates in italics.

    With `save=True` also rendered with matplotlib to `<figure_dir>/component_table_seed_<seed>.png`.
    """
    truth = table[("", "ground truth")]
    dev = table.sub(truth, axis=0).abs()
    converged = table.attrs["converged"]
    style = (table.style
             .format("{:.4f}")
             .background_gradient(cmap=ERROR_CMAP, gmap=dev.to_numpy(), axis=None, vmin=0)
             .apply(lambda _: converged.map(lambda ok: "" if ok else "font-style: italic"), axis=None))
    caption = (caption + " · " if caption else "") + "italic = not converged (max_iter)"
    display(style.set_caption(caption))
    if save and table.attrs.get("figure_dir"):
        fig = _component_table_figure(table, dev, caption)
        _save(fig, table.attrs["figure_dir"], f"component_table_seed_{table.attrs['seed']}.png", dpi)
        plt.close(fig)


def _component_table_figure(table, dev, caption):
    """Matplotlib rendering of a component table with the same shading as the notebook view."""
    converged = table.attrs["converged"].to_numpy()
    groups = table.columns.get_level_values(0)
    snrs = table.columns.get_level_values(1)
    # group label in the group's first cell, except the last group: its last cell, right-aligned
    group_row = ["", ""] + [g if i == 0 or g != groups[i - 1] else "" for i, g in enumerate(groups)]
    last = groups[-1]
    if (groups == last).sum() > 1:
        group_row = [g if g != last else "" for g in group_row[:-1]] + [last]
    snr_row = ["solver", "component"] + [str(s) for s in snrs]
    body = []
    for i, (solver, component) in enumerate(table.index):
        first = i == 0 or table.index[i - 1][0] != solver
        body.append([solver if first else "", component] + ["" if pd.isna(v) else f"{v:.4f}" for v in table.iloc[i]])
    rows = [group_row, snr_row] + body

    chars = np.array([max(len(r[c]) for r in rows[1:]) + 3 for c in range(len(snr_row))], dtype=float)
    fig, ax = plt.subplots(figsize=(0.095 * chars.sum() + 0.4, 0.26 * len(rows) + 0.5))
    ax.axis("off")
    cells = ax.table(cellText=rows, cellLoc="center", bbox=[0, 0, 1, 1])
    cells.auto_set_font_size(False)
    cells.set_fontsize(9)
    norm = Normalize(0, max(np.nanmax(dev.to_numpy()), 1e-12))
    for (r, c), cell in cells.get_celld().items():
        cell.set_width(chars[c] / chars.sum())
        cell.set_edgecolor("white")
        cell.set_linewidth(1.5)
        text = cell.get_text()
        if r < 2 or c < 2:
            cell.set_facecolor("none")
            cell.set_edgecolor("none")
            if r < 2:
                text.set_fontweight("bold")
            if c < 2 or (r == 0 and group_row[c]):
                align = "right" if r == 0 and c == len(group_row) - 1 else "left"
                cell._loc = align
                text.set_horizontalalignment(align)
                text.set_clip_on(False)
            continue
        if c == 2:
            continue  # ground truth: unshaded
        i = r - 2
        if pd.isna(dev.iat[i, c - 2]):
            continue
        color = ERROR_CMAP(norm(dev.iat[i, c - 2]))
        cell.set_facecolor(color)
        luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
        text.set_color("white" if luminance < 0.45 else "#0b0b0b")
        if not converged[i, c - 2]:
            text.set_fontstyle("italic")
    ax.set_title(caption, loc="left", fontsize=10)
    return fig
''')

md("### Settings")

code(r"""
DATASET = "FBrCl_asm"
PREPS = {
    # label: (folder under Data/ and Results/, max_peak_fraction)
    "min baseline": ("2D_baseline_correction_min", 0.1),
    "median baseline": ("2D_baseline_median", 0.1),
    "clipped, thr 5": ("2D_clipped_thr_5", 0.0),
}
SEEDS = [0, 1, 2, 3, 4]
SOLVERS = ["constrained", "magnetstein"]
MD = 0.1
COSTS = (0.05, 0.05)
P = 1
NOISE = "clip"
NOISE_SEED = 0
TABLE_SNRS = [2, 5, 10, 25, 50, 100]
PARITY_SNRS = [2, 10, 25, 50, 100]
FIGURE_DIR = f"../Figures/{DATASET}/gaussian_noise_mixture_seeds"

sweeps = load_seed_sweeps(DATASET, PREPS, SEEDS, SOLVERS, MD, *COSTS, P, NOISE, NOISE_SEED)
print(f"{len(sweeps)} rows, {(~sweeps['success']).sum()} not converged, missing runs: {sweeps.attrs['missing'] or 'none'}")
display(sweeps.groupby(["preprocessing", "solver", "seed"], observed=True)["success"].agg(["sum", "size"])
        .rename(columns={"sum": "converged", "size": "SNRs"}).unstack("seed"))
""")

md("""
### ground truth per mixture seed

Proportions from `simulated_gt.csv` (seed 0) and `simulated_gt_{seed}.csv`, identical for the three preprocessings.
""")

code(r"""
display(ground_truth(sweeps).style.format("{:.4f}"))
""")

md("""
## L1 error vs SNR

One line per mixture seed; the black line is the mean over seeds. Rows: solver, columns: preprocessing.
""")

code(r"""
plot_error_per_seed(sweeps, DATASET, save_dir=FIGURE_DIR)
""")

md("""
Mean over seeds (line) and the range from the best to the worst seed (band), per solver.
""")

code(r"""
plot_error_spread(sweeps, DATASET, save_dir=FIGURE_DIR)
""")

code(r"""
plot_preprocessing_mean(sweeps, DATASET, save_dir=FIGURE_DIR)
""")

md("""
## proportions per component

One figure per preprocessing; rows: mixture seed, columns: component, dashed: true proportion of that seed.
""")

code(r"""
for prep in PREPS:
    plot_components_per_seed(sweeps, prep, DATASET, save_dir=FIGURE_DIR)
""")

md("""
## parity plots

Estimated vs true proportion, one figure per solver; one point per component and mixture seed (5 seeds × 3
components = 15 points per panel). Rows: preprocessing, columns: SNR. Panel text: mean and largest
|estimate − true| over the 15 points, in percentage points.
""")

code(r"""
for solver in SOLVERS:
    plot_parity_seeds(sweeps, solver, PARITY_SNRS, DATASET, save_dir=FIGURE_DIR)
""")

md("""
## tables

### L1 error per seed

Rows: solver, mixture seed and preprocessing; columns: SNR. Shading by value; bold = lowest error of the three
preprocessings for that solver, seed and SNR.
""")

code(r"""
show_error_table(error_table(sweeps), caption=f"{DATASET} — L1 error, etc = {COSTS[0]}, thtc = {COSTS[1]}, p = {P}")
""")

md("""
### L1 error over seeds

Mean, standard deviation and maximum of the L1 error over the mixture seeds, per preprocessing and solver.
""")

code(r"""
show_value_table(seed_summary_table(sweeps),
                 caption=f"{DATASET} — L1 error over seeds {', '.join(map(str, SEEDS))}")
""")

md("""
### error per component

Mean |estimate − true| over the mixture seeds, in percentage points.
""")

code(r"""
show_value_table(component_error_table(sweeps, TABLE_SNRS), fmt="{:.2f}",
                 caption=f"{DATASET} — mean |ŵ − w| over seeds [pp]")
""")

md("""
### estimated proportions per seed

One table per mixture seed. Rows: components (grouped by solver); columns: ground truth of the seed, then the estimate
for each preprocessing at SNR 2, 5, 10, 25, 50 and 100. Shading: `|estimate − ground truth|`.
""")

code(r"""
for seed in SEEDS:
    show_component_table(
        seed_component_table(sweeps, seed, TABLE_SNRS, figure_dir=FIGURE_DIR),
        caption=f"{DATASET} — mixture seed {seed}, etc = {COSTS[0]}, thtc = {COSTS[1]}, p = {P}",
        save=True,
    )
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "Gaussian_noise_2D_seeds.ipynb"))
