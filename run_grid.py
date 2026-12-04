from glob import glob
import argparse
import os
import shutil

from grid_search import add_common_args, dir_path, res_path, solver_type, run_grid, scale_tag
from utils import load_2d_spectrum, generate_mixture_from_components, load_simulated_mixture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", type=dir_path,
                        help="path to the folder with spectra")
    parser.add_argument("res_path", type=res_path,
                        help="path to the folder where results will be saved")
    parser.add_argument("solver", type=solver_type,
                        help="Which solver to use. Available solvers: deconv, constrained, magnetstein")
    parser.add_argument("mix_path", type=str, nargs="?",
                        help="path to the simulated mixture spectrum; if missing, a mixture is "
                             "generated from the components and saved as simulated_mixture.csv "
                             "next to the components folder")
    add_common_args(parser)
    parser.add_argument("-file_mixture", action="store_true", default=False,
                        help="load the mixture file and filter it as a whole with max_peak_fraction, "
                             "instead of building the mixture from the filtered components weighted by "
                             "simulated_gt.csv next to the mixture file (default)")
    parser.add_argument("-filtered_mixture", action="store_true", default=False,
                        help="no effect, building the mixture from the filtered components is the default; "
                             "accepted so that older commands still run")
    args = parser.parse_args()

    print("data_path", args.data_path)
    print("mix_path", args.mix_path)
    print("res_path", args.res_path)
    print("scale_nucl", args.scale_nucl)
    print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")

    mix_path = args.mix_path
    if not mix_path or not os.path.exists(mix_path):
        generate_mixture_from_components(
            components_path=args.data_path,
            mixture_name="simulated_mixture.csv",
            seed=0,
            v=args.v,
            nuclei_names=["13C", "1H"],
        )
        # generate_mixture_from_components writes next to the components folder.
        mix_path = os.path.join(os.path.dirname(os.path.normpath(args.data_path)),
                                "simulated_mixture.csv")
        print("using generated mixture", mix_path)

    method_path = "T2/grid/cutting_plane" if args.ct else "T2/grid"
    folder_path = f"{args.res_path}/{method_path}/max_peak_{args.mpf}_md_{args.md}_{args.solver}{scale_tag(args.scale_nucl)}"
    os.makedirs(folder_path, exist_ok=True)
    gt_path = os.path.join(os.path.dirname(os.path.normpath(mix_path)), "simulated_gt.csv")
    if os.path.exists(gt_path):
        shutil.copyfile(gt_path, f"{folder_path}/simulated_gt.csv")
    else:
        print(f"warning: no ground truth at {gt_path}")

    components = [load_2d_spectrum(path, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf, verbose=False).normalized()
                  for path in sorted(glob(f"{args.data_path}/*"))]
    if args.v:
        print("number of components", len(components))

    mixture = load_simulated_mixture(mix_path, components, args.mpf,
                                     scale_nucl=args.scale_nucl, from_file=args.file_mixture, verbose=True)

    run_grid(components, mixture, f"{folder_path}/grid_{args.solver}.csv",
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, max_trash_sum=args.max_trash_sum)


if __name__ == "__main__":
    main()
