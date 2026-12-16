"""SNR sweep: deconvolution of a simulated 2D mixture with Gaussian noise at every level in SNRS.

Default (full-grid pipeline, see noise_simulation.py): `data_path` holds the raw Mnova grid exports
of the components (e.g. Data/FBrCl_asm/2D/components) and -preprocess names the processing applied
to the components and to the noisy mixture (abs, min, median, median_thr_K, clip, clip_thr_K).
Noise is added to every grid point of the raw mixture before processing; max_peak_fraction is applied
to the processed mixture as a whole. Besides the sweep, the noiseless mixture is deconvolved
(noiseless_mixture_{solver}.csv). Results are written to
{res_path}/T2/gaussian_noise_full_grid[/cutting_plane]/max_peak_..._{solver}...

-legacy: the construction used for the sweeps computed until 2026-12 (`data_path` holds the
preprocessed components, the mixture is built from the components after max_peak_fraction, or loaded
from mix_path and cut as a whole with -file_mixture, and noise is added at the mixture's points only).
Results go to {res_path}/T2/gaussian_noise_mixture/... as before.
"""
from wnetdeconv.solver import DeconvSolver, ConstrainedSolver, MagnetsteinSolver
from wnet.distances import DistanceMetric

import numpy as np
from glob import glob
import os, time
from concurrent.futures import ProcessPoolExecutor

from utils import load_2d_spectrum, generate_mixture_from_components, add_gaussian_noise, load_simulated_mixture
from grid_search import add_scale_nucl_arg, scale_tag
from noise_simulation import FullGridSimulation, EmptySpectrumError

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

#########################################
# SNRS = [2] + [i*5 for i in range(1, 11)] + [75, 100]
SNRS = [2] + [i*5 for i in range(1, 21)]
#########################################

def load_inputs(data_path, mix_path, gt_name, max_peak, scale_nucl, file_mixture, verbose=False):
    """Filtered, normalised components and the noiseless simulated mixture."""
    components = []
    for path in sorted(glob(f"{data_path}/*")):
        s = load_2d_spectrum(path,
                            scale_nucl=scale_nucl,
                            max_peak_fraction=max_peak,
                            )
        components.append(s.normalized())
    mixture = load_simulated_mixture(mix_path, components, max_peak,
                                    scale_nucl=scale_nucl, from_file=file_mixture,
                                    verbose=verbose,
                                    gt_name=gt_name)
    return components, mixture

# Per-process inputs, set by init_worker (spectra are C++ objects, so every worker
# loads its own copy instead of receiving them pickled).
_WORKER = {}

def init_worker(cfg):
    components, mixture = load_inputs(cfg["data_path"], cfg["mix_path"], cfg["gt_name"],
                                      cfg["max_peak"], cfg["scale_nucl"], cfg["file_mixture"])
    _WORKER.update(cfg=cfg, components=components, mixture=mixture)

def build_solver(cfg, mixture_noisy, components):
    if cfg["solver"] == "constrained":
        return ConstrainedSolver(
            empirical_spectrum=mixture_noisy,
            theoretical_spectra=components,
            distance=DistanceMetric.LINF,
            max_distance=cfg["md"],
            experimental_trash_cost=cfg["mtd"],
            theoretical_trash_cost=cfg["mtd_th"],
            p=cfg["p"],
        )
    if cfg["solver"] == "magnetstein":
        return MagnetsteinSolver(
            empirical_spectrum=mixture_noisy,
            theoretical_spectra=components,
            distance=DistanceMetric.LINF,
            MTD=cfg["mtd"],
            MTD_th=cfg["mtd_th"],
            p=cfg["p"],
        )
    return DeconvSolver(
        empirical_spectrum=mixture_noisy,
        theoretical_spectra=components,
        distance=DistanceMetric.LINF,
        max_distance=cfg["md"],
        experimental_trash_cost=cfg["mtd"],
        theoretical_trash_cost=cfg["mtd_th"],
        p=cfg["p"],
    )

def run_snr(snr):
    """Deconvolve the mixture with noise at one SNR level; independent of the other levels.

    Returns (snr, sigma, x, cost, success, message, optimization_time), where
    optimization_time is the time spent in the optimizer, excluding solver construction.
    """
    cfg = _WORKER["cfg"]
    components = _WORKER["components"]
    mixture = _WORKER["mixture"]

    sigma = mixture.intensities.max() / snr
    # The noise seed is the same for every SNR, so each level is reproducible on its own.
    mixture_noisy = add_gaussian_noise(mixture, sigma=sigma, seed=cfg["noise_seed"], baseline=cfg["noise"])
    mixture_noisy = mixture_noisy.normalized()

    solver = build_solver(cfg, mixture_noisy, components)

    t = time.time()
    result = solver.optimize_cutting_plane() if cfg["ct"] else solver.optimize()
    opt_time = time.time() - t

    x = [float(r) for r in result.x]
    print(f"solver: {cfg['solver']}, SNR={snr:4.1f}, sigma={sigma:4.6f}, optimum: {result.x}, "
          f"cost: {result.fun:8.6f}, time: {opt_time:.2f} s", flush=True)
    return snr, sigma, x, float(result.fun), bool(result.success), str(result.message), opt_time

def init_worker_full_grid(cfg):
    sim = FullGridSimulation(cfg["data_path"], cfg["preprocess"], cfg["seed"], cfg["max_peak"],
                             cfg["scale_nucl"])
    _WORKER.update(cfg=cfg, sim=sim)

def run_snr_full_grid(snr):
    """Deconvolve the full-grid simulated mixture at one SNR level (None = no noise).

    Returns (snr, sigma, x, cost, success, message, optimization_time, mixture_points). If no point
    is left after processing and max_peak_fraction, x and cost are NaN and success is False.
    """
    cfg = _WORKER["cfg"]
    sim = _WORKER["sim"]
    n_labels = len(sim.labels)
    try:
        # The noise seed is the same for every SNR, so each level is reproducible on its own.
        mixture_noisy, sigma = sim.noisy_mixture(snr, cfg["noise_seed"])
    except EmptySpectrumError as e:
        print(f"solver: {cfg['solver']}, SNR={snr}: {e}", flush=True)
        return snr, None, [float("nan")] * n_labels, float("nan"), False, str(e), 0.0, 0
    n_points = int(mixture_noisy.positions.shape[1])

    solver = build_solver(cfg, mixture_noisy, sim.components)

    t = time.time()
    result = solver.optimize_cutting_plane() if cfg["ct"] else solver.optimize()
    opt_time = time.time() - t

    x = [float(r) for r in result.x]
    print(f"solver: {cfg['solver']}, SNR={snr}, sigma={sigma}, points: {n_points}, optimum: {result.x}, "
          f"cost: {result.fun:8.6f}, time: {opt_time:.2f} s", flush=True)
    return snr, sigma, x, float(result.fun), bool(result.success), str(result.message), opt_time, n_points

def write_rows(path, labels, rows):
    with open(path, "w") as res_out:
        res_out.write(",".join(["snr", "sigma"] + labels
                               + ["cost", "success", "message", "optimization_time", "mixture_points"]) + "\n")
        for snr, sigma, x, fun, success, message, opt_time, n_points in rows:
            res_out.write(f'{snr if snr is not None else "inf"},{sigma if sigma is not None else ""},'
                          f'{",".join(str(r) for r in x)},{fun},{success},"{message}",{opt_time},{n_points}\n')

def main_full_grid(args):
    if args.mix_path or args.file_mixture or args.noise is not None:
        raise SystemExit("mix_path, -file_mixture and -noise are only used with -legacy")
    if not args.preprocess:
        raise SystemExit("-preprocess is required (abs, min, median, median_thr_K, clip or clip_thr_K)")

    method_path = "T2/gaussian_noise_full_grid/cutting_plane" if args.ct else "T2/gaussian_noise_full_grid"
    folder_path = (f"{args.res_path}/{method_path}/max_peak_{args.mpf}_md_{args.md}_etc_{args.mtd}"
                   f"_thtc_{args.mtd_th}_p_{int(args.p)}_{args.solver}{scale_tag(args.scale_nucl)}"
                   f"{f'_seed_{args.seed}' if args.seed != 0 else ''}"
                   f"{f'_noise_seed_{args.noise_seed}' if args.noise_seed != 0 else ''}")
    os.makedirs(folder_path, exist_ok=True)

    cfg = dict(
        data_path=args.data_path, preprocess=args.preprocess, seed=args.seed, max_peak=args.mpf,
        scale_nucl=args.scale_nucl, solver=args.solver, ct=args.ct, p=args.p, md=args.md,
        mtd=args.mtd, mtd_th=args.mtd_th, noise_seed=args.noise_seed,
    )

    # Built once in the main process for the metadata and the CSV header.
    sim = FullGridSimulation(args.data_path, args.preprocess, args.seed, args.mpf, args.scale_nucl,
                             verbose=True)
    sim.write_metadata(folder_path, noise_seed=args.noise_seed, snrs=SNRS)
    labels = sim.labels
    del sim

    levels = [None] + SNRS
    n_jobs = args.j if args.j > 0 else (os.cpu_count() or 1)
    n_jobs = min(n_jobs, len(levels))
    print(f"running the noiseless mixture and {len(SNRS)} SNR levels with {n_jobs} process(es)\n")

    if n_jobs == 1:
        init_worker_full_grid(cfg)
        results = [run_snr_full_grid(snr) for snr in levels]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=init_worker_full_grid,
                                 initargs=(cfg,)) as pool:
            results = list(pool.map(run_snr_full_grid, levels))

    write_rows(f"{folder_path}/noiseless_mixture_{args.solver}.csv", labels, results[:1])
    write_rows(f"{folder_path}/gaussian_noise_mixture_{args.solver}.csv", labels, results[1:])
    print()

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
                        help="-legacy only: path to the simulated mixture file; default: simulated_mixture.csv "
                            "(seed 0) or simulated_mixture_{seed}.csv next to the components folder. "
                            "Generated with -seed if it does not exist")
    parser.add_argument("-seed", type=int, default=0,
                        help="random seed of the simulated mixture proportions (default 0). "
                            "With -legacy it selects the mixture and ground truth files, see mix_path")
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
    parser.add_argument("-j", type=int, default=1,
                        help="number of worker processes running the SNR levels in parallel "
                            "(default 1, sequential; 0 = one per CPU)")

    parser.add_argument("-mtd", type=float, default=0.05, 
                        help="MTD, kappa_mixture")
    parser.add_argument("-mtd_th", type=float, default=0.05,
                        help="MTD_TH, kappa_components")
    parser.add_argument("-preprocess", type=str, default=None,
                        help="processing of the components and of the noisy mixture: abs, min, median, "
                            "median_thr_K, clip or clip_thr_K (required unless -legacy)")
    parser.add_argument("-legacy", action="store_true", default=False,
                        help="use the construction of the sweeps computed until 2026-12 (see above)")
    parser.add_argument("-noise", choices=["clip", "shift"], default=None,
                        help="-legacy only: handling of negative noisy intensities: clip them to 0 (default) or "
                            "shift the whole spectrum by its minimum")
    parser.add_argument("-file_mixture", action="store_true", default=False,
                        help="-legacy only: load the mixture file and filter it as a whole with max_peak_fraction, "
                            "instead of building the mixture from the filtered components weighted by "
                            "simulated_gt.csv next to the mixture file. "
                            "Appends _file_mixture to the results folder name")

    args = parser.parse_args()

    if not args.legacy:
        print("data_path", args.data_path)
        print("res_path", args.res_path)
        print("seed", args.seed)
        print("noise_seed", args.noise_seed)
        print("scale_nucl", args.scale_nucl)
        print("pipeline: full grid, processing", args.preprocess)
        print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")
        main_full_grid(args)
        return

    if args.preprocess:
        raise SystemExit("-preprocess is not used with -legacy")
    args.noise = args.noise or "clip"

    MD = args.md 
    MAX_PEAK = args.mpf 
    SOLVER = args.solver
    CT = args.ct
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
                seed=SEED,
                nuclei_names = ["13C", "1H"],
            )
        mix_path = default_mix_path
        print("using generated mixture", mix_path)

    method_path = "T2/gaussian_noise_mixture/cutting_plane" if CT else "T2/gaussian_noise_mixture"
    folder_path = (f"{args.res_path}/{method_path}/max_peak_{MAX_PEAK}_md_{MD}_etc_{MTD}_thtc_{MTD_TH}_p_{int(P)}"
                f"_noise_{args.noise}_{SOLVER}{scale_tag(args.scale_nucl)}"
                f"{f'_seed_{SEED}' if SEED != 0 else ''}"
                f"{f'_noise_seed_{args.noise_seed}' if args.noise_seed != 0 else ''}"
                f"{'_file_mixture' if args.file_mixture else ''}")
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    cfg = dict(
        data_path=args.data_path, mix_path=mix_path, gt_name=gt_name, max_peak=MAX_PEAK,
        scale_nucl=args.scale_nucl, file_mixture=args.file_mixture,
        solver=SOLVER, ct=CT, p=P, md=MD, mtd=MTD, mtd_th=MTD_TH,
        noise_seed=args.noise_seed, noise=args.noise,
    )

    # Load once in the main process for the CSV header.
    components, _ = load_inputs(args.data_path, mix_path, gt_name, MAX_PEAK, args.scale_nucl,
                                args.file_mixture, verbose=True)
    labels = [s.label for s in components]

    n_jobs = args.j if args.j > 0 else (os.cpu_count() or 1)
    n_jobs = min(n_jobs, len(SNRS))
    print(f"running {len(SNRS)} SNR levels with {n_jobs} process(es)\n")

    if n_jobs == 1:
        init_worker(cfg)
        results = [run_snr(snr) for snr in SNRS]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs, initializer=init_worker, initargs=(cfg,)) as pool:
            results = list(pool.map(run_snr, SNRS))

    # pool.map keeps the input order, so the rows are in SNR order as before.
    with open(f"{folder_path}/gaussian_noise_mixture_{SOLVER}.csv", "w") as res_out:
        res_out.write(",".join(["snr", "sigma"] + labels
                               + ["cost", "success", "message", "optimization_time"]) + "\n")
        for snr, sigma, x, fun, success, message, opt_time in results:
            res_out.write(f'{snr},{sigma},{",".join(str(r) for r in x)},{fun},{success},"{message}",{opt_time}\n')
    print()

if __name__ == "__main__":
    main()