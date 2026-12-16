from glob import glob
import argparse
import os

from grid_search import add_common_args, dir_path, res_path, solver_type, run_grid, scale_tag, grid_values, grid_tag
from utils import load_2d_spectrum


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
    parser.add_argument("solver", type=solver_type,
                        help="Which solver to use. Available solvers: deconv, constrained, magnetstein")
    add_common_args(parser)
    parser.add_argument("-grid_max", type=float, default=None,
                        help="Largest trash cost of the grid (a multiple of 0.005; default: 0.1, "
                             "the grid_search.GRID_VALUES). A non-default value is appended to the "
                             "results folder name.")
    args = parser.parse_args()

    print("components_path", args.components_path)
    print("mixture_path", args.mixture_path)
    print("gt_path", args.gt_path)
    print("res_path", args.res_path)
    print("scale_nucl", args.scale_nucl)
    print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")

    mixture_name = args.mixture_path.split("/")[-1].split(".")[0]
    print("mixture_name", mixture_name)

    method_path = f"T2/grid_{mixture_name}/cutting_plane" if args.ct else f"T2/grid_{mixture_name}"
    folder_path = (f"{args.res_path}/{method_path}/"
                   f"max_peak_{args.mpf}_md_{args.md}_p_{int(args.p)}_{args.solver}{scale_tag(args.scale_nucl)}{grid_tag(args.grid_max)}")
    os.makedirs(folder_path, exist_ok=True)

    components = [load_2d_spectrum(path, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf, verbose=args.v).normalized()
                  for path in sorted(glob(f"{args.components_path}/*"))]
    mixture = load_2d_spectrum(args.mixture_path, scale_nucl=args.scale_nucl, max_peak_fraction=args.mpf,
                               verbose=args.v).normalized()

    if args.v:
        print("number of components", len(components))
        with open(args.gt_path, "r") as f:
            names = next(f)
            real_proportions = next(f)
        print(names.strip())
        print(real_proportions)

    run_grid(components, mixture, f"{folder_path}/grid_{args.solver}.csv",
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, max_trash_sum=args.max_trash_sum,
             grid_values=grid_values(args.grid_max))


if __name__ == "__main__":
    main()
