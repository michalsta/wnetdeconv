"""Draw PNG tables summarising the leave-one-out results (aachmann_leave_one_out.py).

Reads Results/Aachmann/<processing>/leave_one_out_mpf_0.05[_nf_<k>]_..._{weights,residues}.csv
(by default the runs with a noise floor of 8 sigma; -noise_floor none for the runs without) for the standard
and weighted_exp10exp10 processings and writes to <output_dir> (default
Results/Aachmann/leave_one_out_tables_nf_<k>, or Results/Aachmann/leave_one_out_tables_no_noise_floor):

  loo_summary.png              per spectrum: residues without a template, share of weight on
                               own residues (incl. near-duplicates), explained mass, sum(w)
  loo_missing_residues.png     residues without a template: fraction trashed, main recipient
  loo_residue_attribution_<processing>.png
                               every residue of every left-out spectrum: mass, trashed, top template
  loo_weights_<processing>.png spectrum x template matrix of normalised weights
  loo_mtd_th.png               values that differ between mtd_th 0.1 and 1.0

Numeric cells are shaded on one blue scale from 0 (white) to 1 (dark blue).

Usage: python aachmann_loo_tables.py [results_dir] [output_dir] [-noise_floor 8|none]
"""
import argparse
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from utils import nf_tag

PROCESSINGS = {"Aachmann_HSQC": "standard", "weighted_exp10exp10": "weighted"}
STEM = "leave_one_out_mpf_0.05{}_md_0.03_mtd_0.1_mtdth_{}_p_1_scale_13C_10_{}.csv"
NOISE_FLOOR = 8.0   # set from the command line in main()
SPECTRA = ["5_di", "10_di", "3_tri", "4_tri", "8_tri", "2_tetra", "7_tetra",
           "1_tetra_tetra", "6_mono", "9_tetra_tetra_mono"]

BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
HEADER_BG = "#efefef"
GRID = "#d0d0d0"


def floor_text():
    return "no noise floor" if NOISE_FLOOR is None else f"noise floor {NOISE_FLOOR:g}σ"


def load(results_dir, processing, mtd_th):
    base = os.path.join(results_dir, processing)
    w = pd.read_csv(os.path.join(base, STEM.format(nf_tag(NOISE_FLOOR), mtd_th, "weights")))
    r = pd.read_csv(os.path.join(base, STEM.format(nf_tag(NOISE_FLOOR), mtd_th, "residues")))
    return w, r


def own_share(w, r):
    """Normalised weight on templates whose near-duplicate group contains an own residue."""
    out = {}
    for k, g in w.groupby("fraction", sort=False):
        own = set(r[r.fraction == k].residue)
        hit = g.group.str.split("/").apply(lambda m: bool(own & set(m)))
        out[k] = g[hit].weight_normalised.sum()
    return out


def draw_table(cells, columns, path, title, note=None, numeric=None, col_widths=None,
               bold_cells=(), row_height=0.32, fontsize=9.5):
    """cells: list of rows of strings; numeric: same shape, float in [0, 1] or None (unshaded)."""
    n_rows, n_cols = len(cells), len(columns)
    col_widths = col_widths or [1.0] * n_cols
    width = sum(col_widths) + 0.3
    note_lines = []
    if note:
        for paragraph in note.split("\n"):
            note_lines += textwrap.wrap(paragraph, int(width * 15 * 9.5 / fontsize)) or [""]
    note_height = 0.2 + 0.16 * len(note_lines) * (fontsize - 1.5) / 8 if note else 0
    height = (n_rows + 1) * row_height + 0.9 + note_height
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    ax.set_xlim(0, sum(col_widths))
    ax.set_ylim(n_rows + 1, 0)
    ax.axis("off")
    x = np.concatenate([[0], np.cumsum(col_widths)])
    centre_cols = {j for j in range(n_cols)
                   if numeric is not None and any(r[j] is not None for r in numeric)}

    for j, c in enumerate(columns):
        ax.add_patch(plt.Rectangle((x[j], 0), col_widths[j], 1, color=HEADER_BG, lw=0))
        ax.text(x[j] + col_widths[j] / 2, 0.5, c, ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color=TEXT, wrap=True)
    for i, row in enumerate(cells):
        y = i + 1
        for j, val in enumerate(row):
            v = numeric[i][j] if numeric is not None else None
            colour = TEXT
            if v is not None and not np.isnan(v):
                ax.add_patch(plt.Rectangle((x[j] + 0.02, y + 0.04), col_widths[j] - 0.04, 0.92,
                                           color=BLUES(min(max(v, 0), 1)), lw=0))
                colour = "#ffffff" if v > 0.55 else TEXT
            weight = "bold" if (i, j) in bold_cells else "normal"
            ha = "center" if j in centre_cols else "left"
            xt = x[j] + col_widths[j] / 2 if ha == "center" else x[j] + 0.08
            ax.text(xt, y + 0.5, val, ha=ha, va="center", fontsize=fontsize, color=colour,
                    fontweight=weight)
        ax.plot([0, x[-1]], [y + 1, y + 1], color=GRID, lw=0.5)
    ax.plot([0, x[-1]], [1, 1], color=TEXT_SECONDARY, lw=0.8)
    title = "\n".join(textwrap.wrap(title, int(width * 12 * 9.5 / fontsize)))
    if "\n" in title:
        height += 0.25
        fig.set_size_inches(width, height)
    fig.suptitle(title, x=0.02, ha="left", fontsize=fontsize + 2, color=TEXT, y=0.995)
    if note:
        fig.text(0.02, 0.005, "\n".join(note_lines), ha="left", va="bottom", fontsize=fontsize - 1.5,
                 color=TEXT_SECONDARY, wrap=True)
    fig.tight_layout(rect=(0, (note_height / height) if note else 0, 1, 0.97))
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def fmt(v, d=2):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def summary_table(data, out_dir):
    (ws, rs), (ww, rw) = data[("Aachmann_HSQC", "0.1")], data[("weighted_exp10exp10", "0.1")]
    os_s, os_w = own_share(ws, rs), own_share(ww, rw)
    cells, num = [], []
    for k in SPECTRA:
        res = rs[rs.fraction == k]
        missing = list(res[~res.available].residue)
        missing = (f"all {len(missing)} 9:* residues" if len(missing) > 3
                   else ", ".join(missing) or "–")
        es, ew = ws[ws.fraction == k].explained.iloc[0], ww[ww.fraction == k].explained.iloc[0]
        ss, sw = ws[ws.fraction == k].sum_w.iloc[0], ww[ww.fraction == k].sum_w.iloc[0]
        g = ws[ws.fraction == k]
        own = set(res.residue)
        foreign = [(t, x) for t, x, grp in zip(g.template, g.weight_normalised, g.group)
                   if x >= 0.03 and not (own & set(grp.split("/")))]
        foreign = ", ".join(f"{t} {x:.2f}" for t, x in sorted(foreign, key=lambda p: -p[1])) or "–"
        cells.append([k, missing, fmt(os_s[k]), fmt(os_w[k]), fmt(es), fmt(ew), fmt(ss), fmt(sw), foreign])
        num.append([None, None, os_s[k], os_w[k], es, ew, None, None, None])
    draw_table(
        cells,
        ["spectrum", "residues without\na template", "own share\nstandard", "own share\nweighted",
         "explained\nstandard", "explained\nweighted", "Σw\nstandard", "Σw\nweighted",
         "other templates ≥ 0.03 (standard)"],
        os.path.join(out_dir, "loo_summary.png"),
        f"Leave-one-out: each spectrum against the consensus of the other nine (md 0.03, mtd 0.1, mtd_th 0.1, {floor_text()})",
        note="Own share: the fraction of the fitted weight (weights normalised to sum 1) that lands on the right "
             "residues. A template counts as right if it is one of the residues assigned to this spectrum on the "
             "slides, or a near-duplicate of one. Near-duplicates are templates whose positions differ by at most 0.1 "
             "(1H ppm, 13C ppm / 10) at every ring position: A/A*/9:A/9:E, 9:B/I, 9:F/C, 9:G/F, H/N. The method cannot "
             "tell them apart, so e.g. A of 7_tetra fitted as 9:E counts as right. 1.00 means no weight on residues that "
             "are not in the fraction; the rest of the weight went to templates of other residues (last column lists "
             "those with >= 0.03).\n"
             "Explained: the fraction of the spectrum's peak mass (normalised maxima intensities) transported to "
             "templates; the rest goes to trash (unmatched peaks, e.g. residues without a template, unassigned peaks or "
             "peaks farther than 0.03 from every template point).\n"
             "10_di: neither M nor N has a template; its own share is the weight on H, a near-duplicate of N.",
        numeric=num, col_widths=[1.6, 1.9, 0.95, 0.95, 0.95, 0.95, 0.8, 0.8, 5.6], row_height=0.42)


def missing_table(data, out_dir):
    (_, rs), (_, rw) = data[("Aachmann_HSQC", "0.1")], data[("weighted_exp10exp10", "0.1")]
    ms, mw = rs[~rs.available].reset_index(drop=True), rw[~rw.available].reset_index(drop=True)
    order = ms.trash_fraction.sort_values(ascending=False).index
    cells, num = [], []
    for i in order:
        a, b = ms.loc[i], mw.loc[i]

        def recip(row):
            return "–" if pd.isna(row.top_template) or row.top_template == "" else f"{row.top_template} ({row.top_fraction:.2f})"
        cells.append([a.residue, a.fraction, fmt(a.mass), fmt(a.trash_fraction), fmt(b.trash_fraction),
                      recip(a), recip(b)])
        num.append([None, None, None, a.trash_fraction, b.trash_fraction, None, None])
    draw_table(
        cells,
        ["residue", "spectrum", "peak mass", "trashed\nstandard", "trashed\nweighted",
         "main recipient\nstandard", "main recipient\nweighted"],
        os.path.join(out_dir, "loo_missing_residues.png"),
        f"Residues with no template in the leave-one-out library: where their peak mass went ({floor_text()})",
        note="Peak mass: normalised intensity of the maxima within 0.03 of the residue's assigned positions (standard "
             "processing). Trashed: fraction of that mass sent to trash. Main recipient: template that received most "
             "of the rest, with the fraction of the residue's mass it took.",
        numeric=num, col_widths=[1.0, 1.9, 0.9, 0.95, 0.95, 1.9, 1.9])


def attribution_table(data, processing, out_dir):
    _, r = data[(processing, "0.1")]
    cells, num, bold = [], [], []
    for i, row in enumerate(r.itertuples()):
        top = "–" if pd.isna(row.top_template) or row.top_template == "" else row.top_template
        if not row.available:
            verdict = "no template"
        elif row.top_assigned:
            verdict = "own"
        else:
            verdict = "other"
        cells.append([row.fraction, row.residue, "yes" if row.available else "no", fmt(row.mass),
                      fmt(row.explained_fraction), fmt(row.trash_fraction), top,
                      fmt(row.top_fraction), verdict])
        num.append([None, None, None, None, row.explained_fraction, row.trash_fraction, None,
                    row.top_fraction, None])
        if not row.available:
            bold.append((i, 1))
    draw_table(
        cells,
        ["spectrum", "residue", "template\nin library", "peak mass", "explained", "trashed",
         "top template", "top\nfraction", "top is"],
        os.path.join(out_dir, f"loo_residue_attribution_{PROCESSINGS[processing]}.png"),
        f"Leave-one-out, {PROCESSINGS[processing]} processing: fate of each residue's peak mass ({floor_text()})",
        note="Peak mass: maxima within 0.03 of the residue's assigned positions; a maximum shared by several residues "
             "is counted for each. 'own': the top template is a residue of this spectrum; 'other': it is not "
             "(often a near-duplicate, e.g. A -> 9:E). Residues in bold have no template in the library.",
        numeric=num, bold_cells=bold, col_widths=[1.9, 1.1, 0.85, 0.85, 0.85, 0.85, 1.2, 0.8, 1.0],
        row_height=0.28, fontsize=8.5)


def weight_matrix(data, processing, out_dir):
    w, r = data[(processing, "0.1")]
    templates = sorted(set(w.template), key=lambda t: (t.startswith("9:"), t.startswith("mono"), t))
    m = w.pivot_table(index="fraction", columns="template", values="weight_normalised").reindex(
        index=SPECTRA, columns=templates)
    cells, num, bold = [], [], []
    for i, k in enumerate(SPECTRA):
        own = set(r[r.fraction == k].residue)
        row_c, row_n = [k], [None]
        for j, t in enumerate(templates):
            v = m.loc[k, t]
            if np.isnan(v):
                row_c.append("·")          # template absent from this spectrum's library
                row_n.append(None)
            else:
                row_c.append(f"{v:.2f}" if v >= 0.005 else "")
                row_n.append(v)
            if t in own:
                bold.append((i, j + 1))
        cells.append(row_c)
        num.append(row_n)
    draw_table(
        cells, ["spectrum"] + templates,
        os.path.join(out_dir, f"loo_weights_{PROCESSINGS[processing]}.png"),
        f"Leave-one-out, {PROCESSINGS[processing]} processing: normalised template weights ({floor_text()})",
        note="Rows: left-out spectrum. Bold: template of one of the spectrum's own residues. '·': template not in the "
             "library (built only from the left-out spectrum). Blank: weight below 0.005. Near-duplicate groups: "
             "A/A*/9:A/9:E, 9:B/I, 9:F/C, 9:G/F, H/N.",
        numeric=num, bold_cells=bold,
        col_widths=[1.7] + [0.9 if t.startswith("mono") else 0.55 for t in templates], fontsize=7.5,
        row_height=0.36)


def mtd_th_table(data, out_dir):
    cells, num = [], []
    for proc, name in PROCESSINGS.items():
        (w1, r1), (w2, r2) = data[(proc, "0.1")], data[(proc, "1.0")]
        o1, o2 = own_share(w1, r1), own_share(w2, r2)
        for k in SPECTRA:
            s1, s2 = w1[w1.fraction == k].sum_w.iloc[0], w2[w2.fraction == k].sum_w.iloc[0]
            if abs(o1[k] - o2[k]) >= 0.005 or abs(s1 - s2) >= 0.005:
                cells.append([name, k, fmt(o1[k]), fmt(o2[k]), fmt(s1), fmt(s2)])
                num.append([None, None, o1[k], o2[k], None, None])
    draw_table(
        cells, ["processing", "spectrum", "own share\nmtd_th 0.1", "own share\nmtd_th 1.0",
                "Σw\nmtd_th 0.1", "Σw\nmtd_th 1.0"],
        os.path.join(out_dir, "loo_mtd_th.png"),
        f"Leave-one-out: spectra whose results change between mtd_th 0.1 and 1.0 ({floor_text()})",
        note="All other spectra give the same own share and Σw to two decimals.",
        numeric=num, col_widths=[1.1, 1.9, 1.0, 1.0, 0.9, 0.9])


def main():
    global NOISE_FLOOR
    root = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", nargs="?", default=os.path.join(root, "Results", "Aachmann"))
    parser.add_argument("output_dir", nargs="?", default=None,
                        help="default: <results_dir>/leave_one_out_tables_nf_<k>, or "
                             "<results_dir>/leave_one_out_tables_no_noise_floor")
    parser.add_argument("-noise_floor", default="8",
                        help="noise floor of the runs to tabulate, in sigma; 'none' for the runs "
                             "without a floor (default 8)")
    args = parser.parse_args()
    NOISE_FLOOR = None if args.noise_floor.lower() == "none" else float(args.noise_floor)
    results_dir = args.results_dir
    out_dir = args.output_dir or os.path.join(
        results_dir, "leave_one_out_tables" + ("_no_noise_floor" if NOISE_FLOOR is None else nf_tag(NOISE_FLOOR)))
    os.makedirs(out_dir, exist_ok=True)
    data = {(p, th): load(results_dir, p, th) for p in PROCESSINGS for th in ("0.1", "1.0")}
    summary_table(data, out_dir)
    missing_table(data, out_dir)
    for p in PROCESSINGS:
        attribution_table(data, p, out_dir)
        weight_matrix(data, p, out_dir)
    mtd_th_table(data, out_dir)


if __name__ == "__main__":
    main()
