"""Deconvolve each Aachmann HSQC spectrum against residue templates (aachmann_templates.py).

Templates: one per residue, five points of intensity 1, normalised.

-library own (default)
    each spectrum against its own instance templates (residue_templates_instances.csv).
    Within a single oligomer every residue occurs once, so equal HSQC volumes would give
    equal weights; deviations measure how cross-peak volume differs between residues.
    Spectra 1_tetra_tetra and 9_tetra_tetra_mono hold more than one oligomer, and many of
    their templates share cross-peaks, so their weights are not identifiable residue by
    residue.
-library consensus
    each spectrum against all consensus templates (residue_templates_consensus.csv). The
    column `assigned` says whether the template's key is among the residues assigned on
    that spectrum's slide. Several consensus templates describe the same or nearly the
    same residue in different contexts (e.g. D, H and N are all L-Fuc2,4S-(1-; E, J, K and
    L are all L-Fuc4S-(1-), so weight can move between them at little cost.

-empirical grid (default) | maxima
    the spectrum as every grid point above max * mpf, or as its local maxima only
    (utils.load_hsqc_maxima; intensities are peak heights). Against point templates the
    grid lets a mixture of wrong templates fill a broad peak more cheaply than the right
    one; maxima remove that.

Writes one row per (spectrum, template) to
<res_path>/<processing>/<library>_deconv[_maxima]_<settings>.csv: spectrum, template_id, residue,
assigned, weight, weight_normalised (weight / sum of the spectrum's weights), sum_w,
n_points, cost, success, message, optimization_time, and the settings.

Examples:
  python aachmann_self_deconv.py Data/Aachmann_HSQC Results/Aachmann -scale_nucl 13C=10
  python aachmann_self_deconv.py Data/Aachmann_HSQC Results/Aachmann -scale_nucl 13C=10 -library consensus
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from wnet.distances import DistanceMetric

from aachmann_templates import load_residue_templates
from grid_search import dir_path, res_path, scale_nucl_arg, scale_tag
from utils import load_hsqc_matrix, load_hsqc_maxima, nf_tag
from wnetdeconv.solver import DeconvSolver

SPECTRA = ["5_di", "10_di", "3_tri", "4_tri", "8_tri", "2_tetra", "7_tetra",
           "1_tetra_tetra", "6_mono", "9_tetra_tetra_mono"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_path", type=dir_path,
                        help="folder with the matrix CSVs (Data/Aachmann_HSQC or its weighted_exp10exp10)")
    parser.add_argument("res_path", type=res_path, help="folder where results will be saved")
    parser.add_argument("-library", choices=["own", "consensus"], default="own",
                        help="own instance templates per spectrum (default) or all consensus templates")
    parser.add_argument("-templates", default=None,
                        help="instance templates CSV (default: residue_templates_instances.csv "
                             "in Data/Aachmann_HSQC); with -library consensus, the consensus CSV "
                             "is taken from the same folder")
    parser.add_argument("-scale_nucl", type=scale_nucl_arg, required=True,
                        help="'none', or NUCLEUS=FACTOR to divide that axis, e.g. 13C=10")
    parser.add_argument("-mpf", type=float, default=0.05,
                        help="keep matrix points above max * mpf (default 0.05)")
    parser.add_argument("-empirical", choices=["grid", "maxima"], default="grid",
                        help="spectrum as all grid points above the threshold (default) or only "
                             "its local maxima (5 x 5 window) above it, intensities = peak heights")
    parser.add_argument("-md", type=float, default=0.2, help="max_distance (default 0.2)")
    parser.add_argument("-mtd", type=float, default=0.1, help="experimental trash cost (default 0.1)")
    parser.add_argument("-mtd_th", type=float, default=0.1, help="theoretical trash cost (default 0.1)")
    parser.add_argument("-p", type=float, default=1.0, help="Wasserstein order (default 1.0)")
    parser.add_argument("-noise_floor", type=float, default=None,
                        help="also require intensity > noise_floor * noise sigma (robust MAD "
                             "estimate); default: off")
    parser.add_argument("-exclude_flags", nargs="*", default=[],
                        help="drop template points with these flags, e.g. uncertain manual")
    parser.add_argument("-spectra", nargs="+", default=SPECTRA,
                        help="spectra to process (default: all ten)")
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    templates_path = args.templates or os.path.join(root, "Data", "Aachmann_HSQC",
                                                    "residue_templates_instances.csv")
    instances = pd.read_csv(templates_path)
    template_ids = instances.template_id.drop_duplicates().tolist()
    assigned_keys = instances.groupby("spectrum")["key"].agg(set).to_dict()
    consensus_path = os.path.join(os.path.dirname(os.path.abspath(templates_path)),
                                  "residue_templates_consensus.csv")
    if args.library == "consensus":
        if args.exclude_flags:
            raise SystemExit("-exclude_flags works only with -library own")
        consensus_keys = pd.read_csv(consensus_path).key.drop_duplicates().tolist()

    rows = []
    for spectrum in args.spectra:
        matrix = os.path.join(args.data_path, f"{spectrum}.csv")
        if not os.path.exists(matrix):
            # weighted_exp10exp10 files carry a suffix
            matrix = os.path.join(args.data_path, f"{spectrum}_exp10exp10.csv")
        if spectrum not in assigned_keys:
            raise SystemExit(f"no templates for {spectrum} in {templates_path}")
        if args.library == "own":
            ids = [t for t in template_ids if t.split(":")[0] == spectrum]
            names = [t.split(":", 1)[1] for t in ids]
            assigned = [True] * len(ids)
            templates = [t.normalized() for t in load_residue_templates(
                templates_path, args.scale_nucl, ids, exclude_flags=args.exclude_flags)]
        else:
            ids = names = consensus_keys
            assigned = [k in assigned_keys[spectrum] for k in ids]
            templates = [t.normalized() for t in load_residue_templates(
                consensus_path, args.scale_nucl, ids)]
        load = load_hsqc_maxima if args.empirical == "maxima" else load_hsqc_matrix
        empirical = load(matrix, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf,
                         noise_floor=args.noise_floor).normalized()
        solver = DeconvSolver(empirical_spectrum=empirical, theoretical_spectra=templates,
                              distance=DistanceMetric.LINF, p=args.p, max_distance=args.md,
                              experimental_trash_cost=args.mtd, theoretical_trash_cost=args.mtd_th)
        t0 = time.time()
        result = solver.optimize()
        elapsed = time.time() - t0
        w = np.asarray(result.x, dtype=float)
        total = w.sum()
        if args.library == "own":
            shown = "  ".join(f"{n}={x / total:.3f}" for n, x in zip(names, w))
        else:
            # Templates with at least 1% of the weight; '!' marks residues not assigned
            # on the slide, and assigned residues below 1% are listed as missed.
            shown = "  ".join(f"{n}{'' if a else '!'}={x / total:.3f}"
                              for n, x, a in sorted(zip(names, w, assigned), key=lambda t: -t[1])
                              if x / total >= 0.01)
            missed = [n for n, x, a in zip(names, w, assigned) if a and x / total < 0.01]
            if missed:
                shown += f"   missed: {', '.join(missed)}"
        print(f"{spectrum:20s} n_points={len(empirical.intensities):5d} sum(w)={total:.3f}  {shown}")
        for i, n, x, a in zip(ids, names, w, assigned):
            rows.append(dict(spectrum=spectrum, template_id=i, residue=n, assigned=a,
                             weight=x, weight_normalised=x / total if total > 0 else np.nan,
                             sum_w=total, n_points=len(empirical.intensities),
                             cost=float(result.fun), success=bool(result.success),
                             message=str(result.message), optimization_time=elapsed,
                             mpf=args.mpf, noise_floor=args.noise_floor, md=args.md, mtd=args.mtd, mtd_th=args.mtd_th, p=args.p,
                             exclude_flags=";".join(args.exclude_flags),
                             empirical=args.empirical))

    processing = os.path.basename(os.path.normpath(args.data_path))
    out_dir = os.path.join(args.res_path, processing)
    os.makedirs(out_dir, exist_ok=True)
    excl = f"_excl_{'_'.join(sorted(args.exclude_flags))}" if args.exclude_flags else ""
    prefix = "self_deconv" if args.library == "own" else "consensus_deconv"
    if args.empirical == "maxima":
        prefix += "_maxima"
    out = os.path.join(out_dir, f"{prefix}_mpf_{args.mpf}{nf_tag(args.noise_floor)}_md_{args.md}_mtd_{args.mtd}_"
                                f"mtdth_{args.mtd_th}_p_{int(args.p)}{scale_tag(args.scale_nucl)}{excl}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nResults written to", out)


if __name__ == "__main__":
    main()
