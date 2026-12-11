"""Synthetic mixture test on the fucoidan HSQC spectra (Data/Aachmann_HSQC).

Mixes measured HSQC spectra with known proportions and deconvolves the mixture with a
library holding exactly those spectra, over the usual trash-cost grid (grid_search.run_grid).

Two ways to build the mixture (-mix_filter):
  components  each component is filtered with -mpf, normalised, and the mixture is their
              weighted sum. The library and the mixture contain the same points, so the
              true proportions are recoverable exactly; this checks the pipeline.
  mixture     the unfiltered (positive-only) normalised components are mixed and the mixture
              is filtered as a whole with -mpf. The library is still filtered per component,
              so points kept in the mixture need not be in any library spectrum. The
              filter keeps a different fraction of each component: gt.csv holds the
              proportions of the unfiltered spectra, gt_after_filter.csv each
              component's share of the mass left after filtering.

Example:
  python run_aachmann_synthetic.py Data/Aachmann_HSQC Results/Aachmann deconv -scale_nucl 13C=10
"""

from glob import glob
import argparse
import os

import numpy as np
import pandas as pd

from grid_search import add_common_args, dir_path, res_path, solver_type, run_grid, scale_tag
from utils import load_hsqc_matrix
from wnetdeconv.spectrum import Spectrum

# Keeps every positive grid point: used for the unfiltered components in -mix_filter mixture.
POSITIVE_ONLY = 1e-12


def find_spectrum(data_path, name):
    matches = sorted(glob(os.path.join(data_path, f"{name}*.csv")))
    exact = [p for p in matches if os.path.basename(p).split(".")[0] == name]
    if len(exact) == 1:
        return exact[0]
    if len(matches) == 1:
        return matches[0]
    raise SystemExit(f"{name!r}: expected one matching CSV in {data_path}, found {matches}")


def filter_spectrum(spectrum, max_peak_fraction):
    keep = spectrum.intensities > spectrum.intensities.max() * max_peak_fraction
    return Spectrum(positions=spectrum.positions[:, keep],
                    intensities=spectrum.intensities[keep],
                    label=spectrum.label)


def build_mixture(paths, proportions, scale_nucl, mpf, mix_filter):
    """Return (mixture, surviving_proportions).

    surviving_proportions: each component's share of the mass left in the mixture after
    filtering. Equal to `proportions` for mix_filter="components"; for "mixture" the
    filter keeps a different fraction of each component, and this is the split the
    deconvolution can recover. Spectrum addition concatenates points without merging
    them, so the share of every kept point is known.
    """
    if mix_filter == "components":
        parts = [load_hsqc_matrix(p, scale_nucl=scale_nucl, max_peak_fraction=mpf).normalized()
                 for p in paths]
    else:
        parts = [load_hsqc_matrix(p, scale_nucl=scale_nucl, max_peak_fraction=POSITIVE_ONLY).normalized()
                 for p in paths]
    mixture = parts[0] * proportions[0]
    for part, w in zip(parts[1:], proportions[1:]):
        mixture += part * w
    surviving = np.asarray(proportions, dtype=float)
    if mix_filter == "mixture":
        threshold = mixture.intensities.max() * mpf
        surviving = np.array([w * part.intensities[w * part.intensities > threshold].sum()
                              for part, w in zip(parts, proportions)])
        mixture = filter_spectrum(mixture, mpf)
    mixture = mixture.normalized()
    mixture.label = "mixture"
    return mixture, surviving / surviving.sum()


def save_mixture(mixture, scale_nucl, path):
    """Write the mixture in ppm (scaling undone), columns 13C, 1H, i."""
    c = mixture.positions[0] * scale_nucl.get("13C", 1)
    h = mixture.positions[1] * scale_nucl.get("1H", 1)
    pd.DataFrame({"13C": c, "1H": h, "i": mixture.intensities}).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_path", type=dir_path,
                        help="folder with the matrix CSVs (Data/Aachmann_HSQC or its weighted_exp10exp10)")
    parser.add_argument("res_path", type=res_path,
                        help="folder where results will be saved")
    parser.add_argument("solver", type=solver_type,
                        help="Which solver to use. Available solvers: deconv, constrained, magnetstein")
    add_common_args(parser)
    parser.add_argument("-components", nargs="+", default=["5_di", "10_di"],
                        help="spectra to mix, by file name without extension or with a unique "
                             "prefix (default: 5_di 10_di)")
    parser.add_argument("-w", type=float, nargs="+", default=None,
                        help="true proportions, one per component, normalised to sum 1 "
                             "(default: 0.3 0.7 for two components, otherwise uniform)")
    parser.add_argument("-mix_filter", choices=["components", "mixture"], default="components",
                        help="filter the components before mixing (default) or the mixture as a whole")
    args = parser.parse_args()

    paths = [find_spectrum(args.data_path, name) for name in args.components]
    labels = [os.path.basename(p).split(".")[0] for p in paths]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"components must be distinct, got {labels}")

    if args.w is None:
        w = [0.3, 0.7] if len(paths) == 2 else [1.0] * len(paths)
    else:
        w = args.w
    if len(w) != len(paths):
        raise SystemExit(f"-w has {len(w)} values for {len(paths)} components")
    if any(x < 0 for x in w) or sum(w) <= 0:
        raise SystemExit(f"-w must be non-negative with a positive sum, got {w}")
    proportions = np.asarray(w, dtype=float) / sum(w)

    print("data_path", args.data_path)
    print("components", labels)
    print("true proportions", dict(zip(labels, proportions.round(6))))
    print("mix_filter", args.mix_filter)
    print("scale_nucl", args.scale_nucl)
    print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")

    components = [load_hsqc_matrix(p, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf,
                                   verbose=args.v).normalized()
                  for p in paths]
    mixture, surviving = build_mixture(paths, proportions, args.scale_nucl, args.mpf, args.mix_filter)
    print("points per component", {c.label: len(c.intensities) for c in components})
    print("points in mixture", len(mixture.intensities))
    print("proportions of the mass left after filtering", dict(zip(labels, surviving.round(6))), "\n")

    processing = os.path.basename(os.path.normpath(args.data_path))
    w_tag = "_".join(f"{x:g}" for x in proportions.round(4))
    mixture_dir = os.path.join(args.res_path, processing,
                               f"{'+'.join(labels)}_w_{w_tag}_mix_filter_{args.mix_filter}")
    method = "cutting_plane" if args.ct else "optimize"
    folder_path = os.path.join(mixture_dir, method,
                               f"max_peak_{args.mpf}_md_{args.md}_p_{int(args.p)}_{args.solver}"
                               f"{scale_tag(args.scale_nucl)}")
    os.makedirs(folder_path, exist_ok=True)

    pd.DataFrame([proportions], columns=labels).to_csv(os.path.join(folder_path, "gt.csv"), index=False)
    pd.DataFrame([surviving], columns=labels).to_csv(os.path.join(folder_path, "gt_after_filter.csv"),
                                                     index=False)
    save_mixture(mixture, args.scale_nucl, os.path.join(folder_path, "mixture.csv"))

    run_grid(components, mixture, os.path.join(folder_path, f"synthetic_{args.solver}.csv"),
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, max_trash_sum=args.max_trash_sum)


if __name__ == "__main__":
    main()
