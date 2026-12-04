"""Grid search over experimental/theoretical trash costs on the Magnetstein datasets.

Reads Data/Magnetstein/e{N}: every file but the last (in sorted order) is a
component, the last one is the mixture. The proportion columns of the output CSV
are named after the header of
Data/Magnetstein/real_proportions_area/real_proportions_e{N}.csv.

The grid is computed by grid_search.run_grid: in parallel, resumable, and
stoppable with stop_grid.sh. Results go to
Results/Magnetstein/T2[/cutting_plane]/max_peak_{mpf}_md_{md}_{solver}/e{N}/grid_{solver}.csv
"""

from glob import glob
import argparse
import os

from grid_search import add_common_args, solver_type, run_grid
from utils import load_1d_spectrum

# Grid values from the paper: 0.01, 0.02, ..., 0.30 on both axes.
GRID_VALUES = [i / 100 for i in range(1, 31)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", type=int,
                        help="Number corresponding to the experiment in Magnetstein dataset")
    parser.add_argument("solver", type=solver_type,
                        help="Which solver to use. Available solvers: deconv, constrained, magnetstein")
    add_common_args(parser, scale_nucl=False)
    args = parser.parse_args()

    N = args.experiment
    print("experiment number", N)
    print(f"{args.solver} {'cutting_plane' if args.ct else ''}\n")

    gt_path = f"Data/Magnetstein/real_proportions_area/real_proportions_e{N}.csv"
    with open(gt_path) as f:
        labels = next(f).strip().split(",")
    print(labels)

    method_path = "T2/cutting_plane" if args.ct else "T2"
    folder_path = f"Results/Magnetstein/{method_path}/max_peak_{args.mpf}_md_{args.md}_{args.solver}/e{N}"
    os.makedirs(folder_path, exist_ok=True)

    data_path = f"Data/Magnetstein/e{N}"
    spectra = [load_1d_spectrum(path, max_peak_fraction=args.mpf, verbose=False).normalized()
               for path in sorted(glob(f"{data_path}/*"))]
    components = spectra[:-1]
    mixture = spectra[-1]

    if len(labels) != len(components):
        raise SystemExit(f"{len(components)} components in {data_path} but "
                         f"{len(labels)} columns in {gt_path}")
    if args.v:
        print("number of components", len(components))
        print("component files -> labels:",
              dict(zip([c.label for c in components], labels)))
    # The CSV columns are taken from the component labels.
    for c, label in zip(components, labels):
        c.label = label

    run_grid(components, mixture, f"{folder_path}/grid_{args.solver}.csv",
             solver=args.solver, md=args.md, p=args.p, ct=args.ct,
             n_workers=args.j, fresh=args.fresh, grid_values=GRID_VALUES,
             max_trash_sum=args.max_trash_sum)
    print()


if __name__ == "__main__":
    main()
