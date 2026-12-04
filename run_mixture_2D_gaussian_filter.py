from glob import glob
import argparse
import os

from grid_search import add_common_args, dir_path, res_path, solver_type, run_grid, scale_tag
from utils import load_2d_spectrum, generate_mixture_from_components, load_simulated_mixture


def blurred_path(path):
    if os.path.exists(path):
        # A folder holds blurred components (a mixture is generated from them)
        # a file is the blurred mixture itself.
        return (path, os.path.isdir(path))
    raise argparse.ArgumentTypeError(f"blurred_path:{path} does not exist")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", type=dir_path,
                        help="path to the folder with spectra")
    parser.add_argument("blurred_path", type=blurred_path,
                        help="path to the folder with blurred spectra either blurred components or mixture")
    parser.add_argument("res_path", type=res_path,
                        help="path to the folder where results will be saved")
    parser.add_argument("solver", type=solver_type,
                        help="Which solver to use. Available solvers: deconv, constrained, magnetstein")
    add_common_args(parser)
    parser.add_argument("-file_mixture", action="store_true", default=False,
                        help="load the blurred mixture file and filter it as a whole with "
                             "max_peak_fraction, instead of building the mixture from the filtered "
                             "blurred components weighted by simulated_gt.csv (default)")
    args = parser.parse_args()

    print("data_path", args.data_path)
    print("blurred_path", args.blurred_path)
    print("res_path", args.res_path)
    print("scale_nucl", args.scale_nucl)
    print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")

    path, is_components_folder = args.blurred_path
    if is_components_folder:
        generate_mixture_from_components(
            components_path=path,
            mixture_name="simulated_mixture.csv",
            seed=0,
            v=args.v,
            nuclei_names=["13C", "1H"],
        )
        # generate_mixture_from_components writes next to the components folder.
        blurred_mix_path = os.path.join(os.path.dirname(os.path.normpath(path)),
                                        "simulated_mixture.csv")
    else:
        blurred_mix_path = path

    method_path = ("T2/gaussian_filter_mixture/cutting_plane" if args.ct
                   else "T2/gaussian_filter_mixture")
    folder_path = (f"{args.res_path}/{method_path}/"
                   f"max_peak_{args.mpf}_md_{args.md}_p_{int(args.p)}_{args.solver}{scale_tag(args.scale_nucl)}")
    os.makedirs(folder_path, exist_ok=True)

    components = [load_2d_spectrum(p, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf, verbose=True).normalized()
                  for p in sorted(glob(f"{args.data_path}/*"))]
    if args.v:
        print("n spectra", len(components))
        print([s.label for s in components])

    # The blurred components sit in the folder given, or in `components` next to the mixture file.
    blurred_components_path = path if is_components_folder else os.path.join(
        os.path.dirname(os.path.normpath(path)), "components")
    blurred_components = [load_2d_spectrum(p, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf, verbose=False).normalized()
                          for p in sorted(glob(f"{blurred_components_path}/*"))]
    mixture = load_simulated_mixture(blurred_mix_path, blurred_components, args.mpf,
                                     scale_nucl=args.scale_nucl, from_file=args.file_mixture, verbose=True)

    with open(f"{os.path.dirname(blurred_mix_path)}/simulated_gt.csv", "r") as f:
        labels = next(f).strip().split(",")
        print(labels)
        gt_proportions = [float(v) for v in next(f).strip().split(",")]
        print(gt_proportions)
        print()

    run_grid(components, mixture, f"{folder_path}/gaussian_filter_mixture_{args.solver}.csv",
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, max_trash_sum=args.max_trash_sum)


if __name__ == "__main__":
    main()
