from wnetdeconv.solver import DeconvSolver, ConstrainedSolver, MagnetsteinSolver
from wnet.distances import DistanceMetric

import numpy as np
from glob import glob
import os, shutil, sys, time

from utils import load_2d_spectrum, generate_mixture_from_components, add_gaussian_noise, load_simulated_mixture
from grid_search import add_scale_nucl_arg, scale_tag

import argparse

def dir_path(path):
    if os.path.isdir(path):
        return path
    else:
        raise argparse.ArgumentTypeError(f"data_path:{path} is not a valid path")

def res_path(path):
    if os.path.exists(path):
        if os.path.isdir(path):
            return path
        else:
            raise argparse.ArgumentTypeError(f"res_path:{path} is not a valid path")
    else:
        os.makedirs(path)
        return path

def solver_type(solver):
    if solver not in ["deconv", "constrained", "magnetstein"]:
        raise argparse.ArgumentTypeError("Invalid solver name. Available solvers: deconv, constrained, magnetstein")
    else:
        return solver

def simulated_names(seed):
    """File names of the simulated mixture and its ground truth for a given seed.

    Seed 0 keeps the original names (simulated_mixture.csv, simulated_gt.csv);
    other seeds get the seed appended (simulated_mixture_{seed}.csv, simulated_gt_{seed}.csv).
    """
    if seed == 0:
        return "simulated_mixture.csv", "simulated_gt.csv"
    return f"simulated_mixture_{seed}.csv", f"simulated_gt_{seed}.csv"

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("data_path", type=dir_path, 
                        help="path to the folder with spectra")
    parser.add_argument("res_path", type=res_path, 
                        help="path to the folder where results will be saved")
    parser.add_argument("solver", type=solver_type, 
                        help="Which solver to use. Available solvers: deconv, constrained, magnetstein")

    parser.add_argument("mix_path", type=str, nargs="?",
                        help="path to the simulated mixture file; default: simulated_mixture.csv "
                            "(seed 0) or simulated_mixture_{seed}.csv next to the components folder. "
                            "Generated with -seed if it does not exist")
    parser.add_argument("-seed", type=int, default=0,
                        help="random seed of the simulated mixture proportions (default 0). "
                            "Selects the mixture and ground truth files, see mix_path")
    parser.add_argument("-noise_seed", type=int, default=0,
                        help="random seed of the Gaussian noise added to the mixture (default 0). "
                            "A value other than 0 is appended to the results folder name")

    add_scale_nucl_arg(parser)
    parser.add_argument("-md", type=float, default=0.1,
                        help="Value of `max_distance` for solver")
    parser.add_argument("-mpf", type=float, default=0.01, 
                        help="Value of `max_peak_fraction` used in load_2d_spectra")
    parser.add_argument("-ct", action="store_true", default=False,
                        help="Optimize using cutting_plane")
    parser.add_argument("-p", type=float, default=1.0,
                        help="Wasserstein transport order (default 1.0) for wnetdeconv solvers")
    parser.add_argument("-v", action="store_true", default=False,
                        help="Print additional information")

    parser.add_argument("-mtd", type=float, default=0.05, 
                        help="MTD, kappa_mixture")
    parser.add_argument("-mtd_th", type=float, default=0.05,
                        help="MTD_TH, kappa_components")
    parser.add_argument("-noise", choices=["clip", "shift"], default="clip",
                        help="handling of negative noisy intensities: clip them to 0 (default) or "
                            "shift the whole spectrum by its minimum")
    parser.add_argument("-file_mixture", action="store_true", default=False,
                        help="load the mixture file and filter it as a whole with max_peak_fraction, "
                            "instead of building the mixture from the filtered components weighted by "
                            "simulated_gt.csv next to the mixture file (default)")

    args = parser.parse_args()

    MD = args.md 
    MAX_PEAK = args.mpf 
    SOLVER = args.solver
    CT = args.ct
    V = args.v
    P = args.p

    MTD = args.mtd
    MTD_TH = args.mtd_th

    print("data_path", args.data_path)
    print("mix_path", args.mix_path)
    print("res_path", args.res_path)
    print("seed", args.seed)
    print("noise_seed", args.noise_seed)
    print("scale_nucl", args.scale_nucl)
    print("noise", args.noise)
    print(f"{SOLVER} {"cutting_plane" if CT else ""}\n")

    SEED = args.seed
    mixture_name, gt_name = simulated_names(SEED)
    # generate_mixture_from_components writes next to the components folder.
    default_mix_path = os.path.join(os.path.dirname(os.path.normpath(args.data_path)), mixture_name)
    mix_path = args.mix_path if args.mix_path else default_mix_path
    if not os.path.exists(mix_path):
        generate_mixture_from_components(
                components_path=args.data_path,
                mixture_name=mixture_name,
                gt_name=gt_name,
                seed=SEED,
                v=V,
                nuclei_names = ["13C", "1H"],
            )
        mix_path = default_mix_path
        print("using generated mixture", mix_path)

    method_path = "T2/gaussian_noise_mixture/cutting_plane" if CT else "T2/gaussian_noise_mixture"
    folder_path = (f"{args.res_path}/{method_path}/max_peak_{MAX_PEAK}_md_{MD}_etc_{MTD}_thtc_{MTD_TH}_p_{int(P)}"
                f"_noise_{args.noise}_{SOLVER}{scale_tag(args.scale_nucl)}"
                f"{f'_seed_{SEED}' if SEED != 0 else ''}"
                f"{f'_noise_seed_{args.noise_seed}' if args.noise_seed != 0 else ''}")
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    if V:
        logs_path = f"{folder_path}/logs"
        if not os.path.exists(logs_path):
            os.mkdir(logs_path)

    components = []
    for path in sorted(glob(f"{args.data_path}/*")):
        s = load_2d_spectrum(path,
                            scale_nucl=args.scale_nucl,
                            max_peak_fraction=MAX_PEAK,
                            verbose=V,
                            )
        s = s.normalized()
        components.append(s)
    if V:
        print("n spectra", len(components))
        print([s.label for s in components])

    gt_path = os.path.join(os.path.dirname(os.path.normpath(mix_path)), gt_name)
    if os.path.exists(gt_path):
        # Saved as simulated_gt.csv in the results folder, whose name already records the seed.
        shutil.copyfile(gt_path, f"{folder_path}/simulated_gt.csv")
    else:
        print(f"warning: no ground truth at {gt_path}")

    mixture = load_simulated_mixture(mix_path, components, MAX_PEAK,
                                    scale_nucl=args.scale_nucl, from_file=args.file_mixture, verbose=True,
                                    gt_name=gt_name)

    MAX_I = mixture.intensities.max()
    # MEAN_I = mixture.intensities.mean()

    res_out = open(f"{folder_path}/gaussian_noise_mixture_{SOLVER}.csv", "w")
    res_out.write(",".join(["snr", "sigma"] + [s.label for s in components] + ["cost", "success", "message"]) + "\n")

    snrs = [2] + [i*5 for i in range(1, 11)]
    for snr in snrs:
        sigma = MAX_I / snr
        # sigma_mean = MEAN_I / snr
        # print(np.round(sigma, 5), np.round(sigma_mean, 5))

        mixture_noisy = add_gaussian_noise(mixture, sigma=sigma, seed=args.noise_seed, baseline=args.noise)
        mixture_noisy = mixture_noisy.normalized()

        if V:
            out_file = open(f"{logs_path}/snr_{snr}.txt", "w")
            sys.stdout = out_file

            if SOLVER == "magnetstein":
                print(f"solver: {SOLVER}, p = {P}, experimental_trash_cost={MTD:4.3f}, theoretical_trash_cost={MTD_TH:8.3f}\n")
            else:
                print(f"solver: {SOLVER}, p = {P}, experimental_trash_cost={MTD:4.3f}, theoretical_trash_cost={MTD_TH:8.3f}, max_distance={MD:4.3f}\n")

            t = time.time()

        if SOLVER == "constrained":
                    solver = ConstrainedSolver(
                        empirical_spectrum=mixture_noisy,
                        theoretical_spectra=components,
                        distance=DistanceMetric.LINF,
                        max_distance = MD,
                        experimental_trash_cost = MTD,
                        theoretical_trash_cost = MTD_TH,
                        p = P,
                    )
        elif SOLVER == "magnetstein":
                    solver = MagnetsteinSolver(
                        empirical_spectrum=mixture_noisy,
                        theoretical_spectra=components,
                        distance=DistanceMetric.LINF,
                        # max_distance = MD,
                        MTD = MTD,
                        MTD_th = MTD_TH,
                        p = P,
                    )
        else:
                    solver = DeconvSolver(
                        empirical_spectrum=mixture_noisy,
                        theoretical_spectra=components,
                        distance=DistanceMetric.LINF,
                        max_distance=MD,
                        experimental_trash_cost = MTD,
                        theoretical_trash_cost = MTD_TH,
                        p = P,
                    )

        if V:        
            print(f"Built {SOLVER} solver in {time.time() - t:.3f} s\n")
            t = time.time()
            print(f"Optimization {"with cutting_plane" if CT else ""}")

        if CT: result = solver.optimize_cutting_plane()
        else: result = solver.optimize()

        res_out.write(f'{snr},{sigma},{",".join([str(r) for r in result.x])},{result.fun},{result.success},"{result.message}"\n')

        if V:
            print()
            print(f"Optimal point: {result.x}")
            print(f"Cost at optimum: {result.fun:.6f}")
            print(f"Success: {result.success}")
            print(f"Message: {result.message}")
            print(f"Optimization time: {time.time() - t:.3f} s")

            sys.stdout = sys.__stdout__ 
            out_file.close()
                
        print(f"solver: {SOLVER}, SNR={snr:4.1f}, sigma={sigma:4.6f}, optimum: {result.x}, cost: {result.fun:8.6f}")

    res_out.close()
    print()

if __name__ == "__main__":
    main()