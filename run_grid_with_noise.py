"""Trash-cost grid on a simulated 2D mixture with Gaussian noise at one SNR.

Default (full-grid pipeline, see noise_simulation.py): `data_path` holds the raw Mnova grid exports
of the components (e.g. Data/FBrCl_asm/2D/components) and -preprocess names the processing applied
to the components and to the noisy mixture (abs, min, median, median_thr_K, clip, clip_thr_K).
Noise is added to every grid point of the raw mixture before processing; max_peak_fraction is applied
to the processed mixture as a whole. -snr 0 runs the noiseless control. Results are written to
{res_path}/T2/grid_gaussian_noise_full_grid[/cutting_plane]/snr_{SNR|inf}_max_peak_{mpf}_md_{md}_p_{p}_{solver}...

-legacy: the construction used for the grids computed until 2026-12 (`data_path` holds the
preprocessed components, the mixture is built from the components after max_peak_fraction, or loaded
from mix_path and cut as a whole with -file_mixture, and noise is added at the mixture's points only).
Results go to {res_path}/T2/grid_gaussian_noise_mixture/... as before.
"""
from glob import glob
import argparse
import os
import shutil

from grid_search import add_common_args, dir_path, res_path, solver_type, run_grid, scale_tag
from utils import (load_2d_spectrum, generate_mixture_from_components, add_gaussian_noise,
                   load_simulated_mixture)
from noise_simulation import FullGridSimulation


def main_full_grid(args):
    if args.mix_path or args.file_mixture or args.noise is not None:
        raise SystemExit("mix_path, -file_mixture and -noise are only used with -legacy")
    if not args.preprocess:
        raise SystemExit("-preprocess is required (abs, min, median, median_thr_K, clip or clip_thr_K)")
    snr = args.snr if args.snr > 0 else None
    snr_tag = snr if snr else "inf"

    method_path = ("T2/grid_gaussian_noise_full_grid/cutting_plane" if args.ct
                   else "T2/grid_gaussian_noise_full_grid")
    folder_path = (f"{args.res_path}/{method_path}/"
                   f"snr_{snr_tag}_max_peak_{args.mpf}_md_{args.md}_p_{int(args.p)}"
                   f"_{args.solver}{scale_tag(args.scale_nucl)}"
                   f"{f'_seed_{args.seed}' if args.seed != 0 else ''}"
                   f"{f'_noise_seed_{args.noise_seed}' if args.noise_seed != 0 else ''}")
    os.makedirs(folder_path, exist_ok=True)

    sim = FullGridSimulation(args.data_path, args.preprocess, args.seed, args.mpf, args.scale_nucl,
                             verbose=True)
    mixture, sigma = sim.noisy_mixture(snr, args.noise_seed)
    sim.write_metadata(folder_path, snr=snr, noise_seed=args.noise_seed, sigma=sigma,
                       mixture_points=int(mixture.positions.shape[1]))
    print(f"SNR={snr_tag}, sigma={sigma}, mixture points {mixture.positions.shape[1]}")

    run_grid(sim.components, mixture,
             f"{folder_path}/grid_gaussian_noise_mixture_{snr_tag}_{args.solver}.csv",
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, max_trash_sum=args.max_trash_sum)


def main_legacy(args):
    if args.seed != 0 or args.noise_seed != 0 or args.preprocess:
        raise SystemExit("-seed, -noise_seed and -preprocess are not used with -legacy")
    if args.snr <= 0:
        raise SystemExit("-legacy needs -snr > 0")
    SNR = args.snr
    noise = args.noise or "clip"

    mix_path = args.mix_path
    if not mix_path or not os.path.exists(mix_path):
        generate_mixture_from_components(
            components_path=args.data_path,
            seed=0,
            v=args.v,
            nuclei_names=["13C", "1H"],
        )
        # generate_mixture_from_components writes next to the components folder.
        mix_path = os.path.join(os.path.dirname(os.path.normpath(args.data_path)),
                                "simulated_mixture.csv")
        print("using generated mixture", mix_path)

    method_path = ("T2/grid_gaussian_noise_mixture/cutting_plane" if args.ct
                   else "T2/grid_gaussian_noise_mixture")
    folder_path = (f"{args.res_path}/{method_path}/"
                   f"snr_{SNR}_max_peak_{args.mpf}_md_{args.md}_p_{int(args.p)}"
                   f"_noise_{noise}_{args.solver}{scale_tag(args.scale_nucl)}")
    os.makedirs(folder_path, exist_ok=True)
    gt_path = os.path.join(os.path.dirname(os.path.normpath(mix_path)), "simulated_gt.csv")
    if os.path.exists(gt_path):
        shutil.copyfile(gt_path, f"{folder_path}/simulated_gt.csv")
    else:
        print(f"warning: no ground truth at {gt_path}")

    components =[load_2d_spectrum(path, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf, verbose=True).normalized()
                  for path in sorted(glob(f"{args.data_path}/*"))]
    if args.v:
        print("n spectra", len(components))
        print([s.label for s in components])

    mixture = load_simulated_mixture(mix_path, components, args.mpf,
                                     scale_nucl=args.scale_nucl, from_file=args.file_mixture, verbose=True)
    sigma = mixture.intensities.max() / SNR
    mixture = add_gaussian_noise(mixture, sigma=sigma, seed=0, baseline=noise).normalized()
    if args.v:
        print(f"SNR={SNR:4.1f}, sigma={sigma:4.6f}, noise baseline={noise}")

    run_grid(components, mixture,
             f"{folder_path}/grid_gaussian_noise_mixture_{SNR}_{args.solver}.csv",
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, max_trash_sum=args.max_trash_sum)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_path", type=dir_path,
                        help="folder with the raw Mnova grid exports of the components "
                             "(with -legacy: the preprocessed components)")
    parser.add_argument("res_path", type=res_path,
                        help="path to the folder where results will be saved")
    parser.add_argument("solver", type=solver_type,
                        help="Which solver to use. Available solvers: deconv, constrained, magnetstein")
    parser.add_argument("mix_path", type=str, nargs="?",
                        help="-legacy only: path to the simulated mixture spectrum; if missing, a mixture "
                             "is generated from the components and saved as simulated_mixture.csv "
                             "next to the components folder")
    add_common_args(parser)
    parser.add_argument("-snr", type=int, default=100,
                        help="signal to noise ratio (sigma = max mixture intensity / snr); "
                             "0 = no noise (full-grid pipeline only)")
    parser.add_argument("-preprocess", type=str, default=None,
                        help="processing of the components and of the noisy mixture: abs, min, median, "
                             "median_thr_K, clip or clip_thr_K (required unless -legacy)")
    parser.add_argument("-seed", type=int, default=0,
                        help="random seed of the mixture proportions (default 0); full-grid pipeline only")
    parser.add_argument("-noise_seed", type=int, default=0,
                        help="random seed of the noise (default 0); full-grid pipeline only")
    parser.add_argument("-legacy", action="store_true", default=False,
                        help="use the construction of the grids computed until 2026-12 (see above)")
    parser.add_argument("-noise", choices=["clip", "shift"], default=None,
                        help="-legacy only: handling of negative noisy intensities: clip them to 0 "
                             "(default) or shift the whole spectrum by its minimum")
    parser.add_argument("-file_mixture", action="store_true", default=False,
                        help="-legacy only: load the mixture file and filter it as a whole with "
                             "max_peak_fraction, instead of building the mixture from the filtered "
                             "components weighted by simulated_gt.csv next to the mixture file")
    args = parser.parse_args()

    print("data_path", args.data_path)
    print("res_path", args.res_path)
    print("scale_nucl", args.scale_nucl)
    print("pipeline", "legacy" if args.legacy else f"full grid, processing {args.preprocess}")
    print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")

    if args.legacy:
        main_legacy(args)
    else:
        main_full_grid(args)


if __name__ == "__main__":
    main()
