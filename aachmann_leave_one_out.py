"""Leave-one-out test of the consensus residue templates on the Aachmann HSQC fractions.

For each fraction k, the consensus library is rebuilt from the instance templates of the
other nine spectra only (aachmann_templates.build_consensus), and fraction k, given as its
local maxima (utils.load_hsqc_maxima), is deconvolved against it with DeconvSolver
(L-inf distance).

A residue of k whose consensus key is built only from k has no template in its library:
its peaks should go to the trash rather than to another residue.

Two tables are written to <res_path>/<processing>/leave_one_out_<settings>_{weights,residues}.csv:

weights   one row per (fraction, library template):
          fraction, template, weight, weight_normalised, assigned (the key is a residue of
          k on its slide), group (templates within 0.1 of each other in the full library,
          joined by '/'), sum_w, explained (empirical mass transported, the rest is
          trash), n_maxima, n_templates, cost, success, message, settings.
residues  one row per residue of k (its instance templates):
          fraction, residue (consensus key), available (a template with this key is in the
          library), n_peaks (maxima within md of the residue's assigned positions),
          mass (normalised intensity of those maxima; a maximum shared by several residues
          is counted for each), explained_fraction, trash_fraction, top_template (library
          template receiving most of that mass), top_fraction, top_assigned.

Example:
  python aachmann_leave_one_out.py Data/Aachmann_HSQC Results/Aachmann -scale_nucl 13C=10
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from wnet.distances import DistanceMetric

from aachmann_templates import build_consensus
from grid_search import dir_path, res_path, scale_nucl_arg, scale_tag
from utils import load_hsqc_maxima, nf_tag
from wnetdeconv.solver import DeconvSolver
from wnetdeconv.spectrum import Spectrum

SPECTRA = ["5_di", "10_di", "3_tri", "4_tri", "8_tri", "2_tetra", "7_tetra",
           "1_tetra_tetra", "6_mono", "9_tetra_tetra_mono"]
GROUP_DISTANCE = 0.1


def scaled(df, scale_nucl):
    return np.vstack([df.C_ppm.to_numpy() / scale_nucl.get("13C", 1),
                      df.H_ppm.to_numpy() / scale_nucl.get("1H", 1)])


def templates_from(consensus, scale_nucl):
    keys = list(dict.fromkeys(consensus.key))
    spectra = []
    for k in keys:
        g = consensus[consensus.key == k]
        spectra.append(Spectrum(positions=scaled(g, scale_nucl), intensities=np.ones(len(g)),
                                label=k).normalized())
    return keys, spectra


def template_groups(consensus):
    """Join templates whose positions differ by at most GROUP_DISTANCE (L-inf, 13C/10)."""
    t = {k: g.set_index("position")[["H_ppm", "C_ppm"]] for k, g in consensus.groupby("key")}
    parent = {k: k for k in t}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k

    for a, b in itertools.combinations(t, 2):
        p = t[a].index.intersection(t[b].index)
        d = np.maximum(abs(t[a].loc[p, "H_ppm"] - t[b].loc[p, "H_ppm"]),
                       abs(t[a].loc[p, "C_ppm"] - t[b].loc[p, "C_ppm"]) / 10).max()
        if d <= GROUP_DISTANCE:
            parent[find(a)] = find(b)
    members = {}
    for k in t:
        members.setdefault(find(k), []).append(k)
    return {k: "/".join(sorted(members[find(k)])) for k in t}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_path", type=dir_path,
                        help="folder with the matrix CSVs (Data/Aachmann_HSQC or its weighted_exp10exp10)")
    parser.add_argument("res_path", type=res_path, help="folder where results will be saved")
    parser.add_argument("-scale_nucl", type=scale_nucl_arg, required=True,
                        help="'none', or NUCLEUS=FACTOR to divide that axis, e.g. 13C=10")
    parser.add_argument("-templates", default=None,
                        help="instance templates CSV (default: Data/Aachmann_HSQC/residue_templates_instances.csv)")
    parser.add_argument("-mpf", type=float, default=0.05, help="maxima above max * mpf (default 0.05)")
    parser.add_argument("-noise_floor", type=float, default=None,
                        help="also require maxima > noise_floor * noise sigma (robust MAD estimate); "
                             "default: off")
    parser.add_argument("-md", type=float, default=0.03, help="max_distance (default 0.03)")
    parser.add_argument("-mtd", type=float, default=0.1, help="experimental trash cost (default 0.1)")
    parser.add_argument("-mtd_th", type=float, default=0.1, help="theoretical trash cost (default 0.1)")
    parser.add_argument("-p", type=float, default=1.0, help="Wasserstein order (default 1.0)")
    parser.add_argument("-spectra", nargs="+", default=SPECTRA, help="fractions to test (default: all ten)")
    args = parser.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    templates_path = args.templates or os.path.join(root, "Data", "Aachmann_HSQC",
                                                    "residue_templates_instances.csv")
    instances = pd.read_csv(templates_path, keep_default_na=False, na_values={"H_ppm": [""], "C_ppm": [""]})
    groups = template_groups(build_consensus(instances))

    weight_rows, residue_rows = [], []
    for k in args.spectra:
        library = build_consensus(instances[instances.spectrum != k])
        keys, templates = templates_from(library, args.scale_nucl)
        own = instances[instances.spectrum == k]
        own_keys = list(dict.fromkeys(own.key))

        matrix = os.path.join(args.data_path, f"{k}.csv")
        if not os.path.exists(matrix):
            matrix = os.path.join(args.data_path, f"{k}_exp10exp10.csv")
        emp = load_hsqc_maxima(matrix, scale_nucl=args.scale_nucl,
                               max_peak_fraction=args.mpf,
                               noise_floor=args.noise_floor).normalized()

        solver = DeconvSolver(empirical_spectrum=emp, theoretical_spectra=templates,
                              distance=DistanceMetric.LINF, p=args.p, max_distance=args.md,
                              experimental_trash_cost=args.mtd, theoretical_trash_cost=args.mtd_th)
        result = solver.optimize()
        w = np.asarray(result.x, dtype=float)
        solver.set_point(w)

        # Empirical mass transported to each template, per maximum.
        n_emp = len(emp.intensities)
        to_template = np.zeros((len(keys), n_emp))
        for t, fl in enumerate(solver.flows()):
            np.add.at(to_template[t], np.asarray(fl.empirical_peak_idx, dtype=int),
                      np.asarray(fl.flow, dtype=float))
        explained_per_peak = to_template.sum(axis=0)
        explained = float(explained_per_peak.sum())
        total = w.sum()

        for key, x in zip(keys, w):
            weight_rows.append(dict(
                fraction=k, template=key, weight=x,
                weight_normalised=x / total if total > 0 else np.nan,
                assigned=key in own_keys, group=groups.get(key, key),
                sum_w=total, explained=explained, n_maxima=n_emp, n_templates=len(keys),
                cost=float(result.fun), success=bool(result.success), message=str(result.message),
                mpf=args.mpf, noise_floor=args.noise_floor, md=args.md, mtd=args.mtd, mtd_th=args.mtd_th, p=args.p))

        # Maxima belonging to each of k's residues: within md (L-inf) of an assigned position.
        pos = emp.positions
        for key in own_keys:
            pts = scaled(own[own.key == key], args.scale_nucl)
            d = np.max(np.abs(pos[:, :, None] - pts[:, None, :]), axis=0)  # (n_emp, n_pts)
            peaks = np.where(d.min(axis=1) <= args.md)[0]
            mass = float(emp.intensities[peaks].sum())
            got = to_template[:, peaks].sum(axis=1)
            top = int(np.argmax(got)) if mass > 0 else None
            residue_rows.append(dict(
                fraction=k, residue=key, available=key in keys, n_peaks=len(peaks), mass=mass,
                explained_fraction=float(got.sum() / mass) if mass > 0 else np.nan,
                trash_fraction=float(1 - got.sum() / mass) if mass > 0 else np.nan,
                top_template=keys[top] if top is not None and got[top] > 0 else "",
                top_fraction=float(got[top] / mass) if top is not None and mass > 0 else np.nan,
                top_assigned=(keys[top] in own_keys) if top is not None and got[top] > 0 else False))

        missing = [r for r in own_keys if r not in keys]
        print(f"{k:20s} maxima={n_emp:3d} explained={explained:.2f} sum(w)={total:.2f}"
              f"  no template for: {', '.join(missing) if missing else '-'}")

    processing = os.path.basename(os.path.normpath(args.data_path))
    out_dir = os.path.join(args.res_path, processing)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"leave_one_out_mpf_{args.mpf}{nf_tag(args.noise_floor)}_md_{args.md}_mtd_{args.mtd}_"
                                 f"mtdth_{args.mtd_th}_p_{int(args.p)}{scale_tag(args.scale_nucl)}")
    pd.DataFrame(weight_rows).to_csv(stem + "_weights.csv", index=False)
    pd.DataFrame(residue_rows).to_csv(stem + "_residues.csv", index=False)
    print("\nResults written to", stem + "_{weights,residues}.csv")


if __name__ == "__main__":
    main()
