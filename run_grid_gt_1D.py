"""Grid search over experimental/theoretical trash costs for 1D (1H) spectra.

1D counterpart of run_grid_gt.py. Reads profile spectra stored as two columns
(ppm, intensity), tab- or comma-separated, without a header. Each spectrum is
preprocessed before deconvolution:

  1. baseline correction: the median intensity is subtracted (the spectra are
     mostly baseline, so the median is a robust estimate of its offset),
  2. negative intensities are set to zero and zero-intensity points removed,
  3. points below noise_threshold_sigma * sigma are removed, where sigma is a
     MAD estimate of the noise level on the baseline-corrected spectrum,
  4. optionally, points below max_peak_fraction * max intensity are removed.

Results are written by grid_search.run_grid (parallel and resumable).
"""

from glob import glob
import argparse
import os

import numpy as np
import pandas as pd

from grid_search import add_common_args, dir_path, res_path, solver_type, run_grid
from wnetdeconv.spectrum import Spectrum_1D


def load_1d_profile(path, baseline=True, noise_threshold_sigma=3.0, max_peak_fraction=None,
                    verbose=False):
    """Load a 1D profile spectrum (ppm, intensity) and preprocess it as described above."""
    label = os.path.basename(path).split(".")[0]
    with open(path) as f:
        sep = "\t" if "\t" in f.readline() else ","
    df = pd.read_csv(path, sep=sep, header=None, usecols=[0, 1], names=["1H", "i"])
    df = df.astype(float)
    total_raw = df.i[df.i > 0].sum()

    if baseline:
        df["i"] = df.i - df.i.median()
    sigma = 1.4826 * np.median(np.abs(df.i - df.i.median()))
    threshold = max(noise_threshold_sigma * sigma, 0.0) if noise_threshold_sigma else 0.0
    df = df[(df.i > 0) & (df.i >= threshold)]
    if max_peak_fraction:
        df = df[df.i > df.i.max() * max_peak_fraction]

    if verbose:
        print(f"{label}: noise sigma {sigma:.4g}, threshold {threshold:.4g}, "
              f"points kept {len(df)}, signal kept {df.i.sum():.6g} (raw positive {total_raw:.6g})")

    return Spectrum_1D(positions=df["1H"].to_numpy(), intensities=df.i.to_numpy(), label=label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("components_path", type=dir_path,
                        help="path to the folder with components spectra")
    parser.add_argument("mixture_path", type=str,
                        help="path to the mixture spectrum")
    parser.add_argument("gt_path", type=str,
                        help="path to the file with real proportions of components in mixture")
    parser.add_argument("res_path", type=res_path,
                        help="path to the folder where results will be saved")
    parser.add_argument("solver", type=solver_type, nargs="?", default="magnetstein",
                        help="Which solver to use (default: magnetstein). "
                             "Available solvers: deconv, constrained, magnetstein")
    parser.add_argument("-nts", type=float, default=3.0,
                        help="Noise threshold in units of the MAD noise sigma (default 3; 0 = only clip negatives)")
    parser.add_argument("-no_baseline", action="store_true", default=False,
                        help="Do not subtract the median baseline")
    parser.add_argument("-grid_max", type=float, default=0.1,
                        help="Largest trash cost in the grid, in ppm (default 0.1)")
    parser.add_argument("-grid_n", type=int, default=20,
                        help="Number of trash cost values per axis (default 20). Without -grid_log the values "
                             "are grid_max * i / grid_n, i = 1..grid_n")
    parser.add_argument("-grid_log", action="store_true", default=False,
                        help="Use grid_n log-spaced values from grid_min to grid_max (both included)")
    parser.add_argument("-grid_min", type=float, default=None,
                        help="Smallest trash cost in the grid, in ppm (required with -grid_log)")
    add_common_args(parser)
    args = parser.parse_args()

    if args.grid_log:
        if args.grid_min is None or not 0 < args.grid_min < args.grid_max:
            parser.error("-grid_log requires 0 < -grid_min < -grid_max")
        # Rounded to 6 significant digits so the values stay readable in the CSV.
        grid_values = [float(f"{v:.6g}") for v in np.geomspace(args.grid_min, args.grid_max, args.grid_n)]
        grid_tag = f"grid_log_{args.grid_min}_{args.grid_max}_{args.grid_n}"
    else:
        if args.grid_min is not None:
            parser.error("-grid_min is only used with -grid_log")
        grid_values = [args.grid_max * i / args.grid_n for i in range(1, args.grid_n + 1)]
        grid_tag = f"grid_{args.grid_max}_{args.grid_n}"

    print("components_path", args.components_path)
    print("mixture_path", args.mixture_path)
    print("gt_path", args.gt_path)
    print("res_path", args.res_path)
    print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")

    mixture_name = os.path.basename(args.mixture_path).split(".")[0]
    method_path = f"T2/grid_{mixture_name}/cutting_plane" if args.ct else f"T2/grid_{mixture_name}"
    baseline_tag = "nobaseline_" if args.no_baseline else ""
    folder_path = (f"{args.res_path}/{method_path}/"
                   f"{baseline_tag}nts_{args.nts}_max_peak_{args.mpf}_md_{args.md}_p_{int(args.p)}"
                   f"_{grid_tag}_{args.solver}")
    os.makedirs(folder_path, exist_ok=True)

    load = dict(baseline=not args.no_baseline, noise_threshold_sigma=args.nts,
                max_peak_fraction=args.mpf, verbose=args.v)
    components = [load_1d_profile(path, **load).normalized()
                  for path in sorted(glob(f"{args.components_path}/*"))]
    mixture = load_1d_profile(args.mixture_path, **load).normalized()

    with open(args.gt_path) as f:
        gt_names = next(f).strip().split(",")
        gt_values = next(f).strip()
    print("components:", [c.label for c in components])
    print("gt columns:", gt_names)
    print("gt values: ", gt_values)
    if len(gt_names) != len(components):
        raise SystemExit(f"{len(components)} components but {len(gt_names)} ground-truth columns")

    print("trash cost grid:", grid_values)
    run_grid(components, mixture, f"{folder_path}/grid_{args.solver}.csv",
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, grid_values=grid_values,
             max_trash_sum=args.max_trash_sum)


if __name__ == "__main__":
    main()
