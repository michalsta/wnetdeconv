"""Fraction of the mixture signal transported at every point of the MEN_MCH_GER grids.

For every grid result grid_<solver>.csv written by run_grid_gt_men_mch_ger.sh
under Results/MEN_MCH_GER, the transport network of that grid point is built
again with the same spectra, solver and trash costs, solved at the stored
proportions, and the flows are summed. The result is written next to the grid
CSV as grid_<solver>_transported.csv with the columns

  experimental_trash_cost, theoretical_trash_cost,
  transported              sum of all flows = fraction of the mixture signal
                           matched to a component (the mixture is normalised
                           to 1); the rest is discarded as trash,
  flow_<component>         mixture signal matched to that component.

Mass that the proportions assign to a component but that is not transported is
charged the same trash price whichever component holds it, so where little is
transported the proportions of the untransported mass are not determined by
the data (several proportion vectors with different errors have the same
optimal cost). The transported fraction shows where that happens.

The networks are built with the default intensity and cost quantisation, not
with the precision refinements of the cutting-plane runs, so the flows can
differ from those at the refined optimum by about 1% of the signal.

Files whose companion CSV already has a row for every grid point are skipped;
-fresh recomputes them.

  python transported_fraction_men_mch_ger.py -j 12
  python transported_fraction_men_mch_ger.py -j 12 -pattern '*clipped_thr_5*'
"""
import argparse
import glob
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from utils import load_2d_spectrum
from wnet.distances import DistanceMetric
from wnetdeconv.solver import ConstrainedSolver, DeconvSolver, MagnetsteinSolver

RESULTS = "Results/MEN_MCH_GER"
DATA = "Data/MEN_MCH_GER"
COMPONENTS = ["geraniol", "menthol", "transmethylcyclohexanol"]
PATH_RE = re.compile(
    r"(?P<crop>2D_[^/]*?)_(?P<proc>clipped_thr_5|clipped|baseline_median)/T2/grid_mixture_(?P<mixture>[^/]+)/"
    r"cutting_plane/max_peak_(?P<mpf>[0-9.]+)_md_(?P<md>[0-9.]+)_p_(?P<p>\d+)_(?P<solver>deconv|constrained|magnetstein)"
    r"(?P<scale>(?:_scale_[0-9A-Za-z]+_[0-9.]+)*)(?:_grid_[0-9.]+)?/grid_(?P=solver)\.csv$")


def parse_scale(tag):
    """'_scale_13C_10' -> {'13C': 10.0}; '' -> {}."""
    return {n: float(f) for n, f in re.findall(r"_scale_([0-9A-Za-z]+)_([0-9.]+)", tag)}


def output_path(csv_path):
    return csv_path[:-len(".csv")] + "_transported.csv"


def is_complete(csv_path):
    out = output_path(csv_path)
    if not os.path.exists(out):
        return False
    return len(pd.read_csv(out)) == len(pd.read_csv(csv_path))


def process(csv_path):
    m = PATH_RE.search(csv_path)
    if m is None:
        raise ValueError(f"unrecognised result path: {csv_path}")
    g = m.groupdict()
    mpf, md, p = float(g["mpf"]), float(g["md"]), float(g["p"])
    scale_nucl = parse_scale(g["scale"])
    data_dir = f"{DATA}/{g['crop']}_{g['proc']}"
    components = [load_2d_spectrum(path, scale_nucl=scale_nucl, max_peak_fraction=mpf).normalized()
                  for path in sorted(glob.glob(f"{data_dir}/components/*"))]
    mixture = load_2d_spectrum(f"{data_dir}/mixture_{g['mixture']}.csv", scale_nucl=scale_nucl,
                               max_peak_fraction=mpf).normalized()
    grid = pd.read_csv(csv_path)
    rows = []
    t0 = time.time()
    for _, row in grid.iterrows():
        etc, thtc = float(row.experimental_trash_cost), float(row.theoretical_trash_cost)
        common = dict(empirical_spectrum=mixture, theoretical_spectra=components,
                      distance=DistanceMetric.LINF, p=p)
        if g["solver"] == "constrained":
            solver = ConstrainedSolver(**common, max_distance=md, experimental_trash_cost=etc,
                                       theoretical_trash_cost=thtc)
        elif g["solver"] == "magnetstein":
            solver = MagnetsteinSolver(**common, MTD=etc, MTD_th=thtc)
        else:
            solver = DeconvSolver(**common, max_distance=md, experimental_trash_cost=etc,
                                  theoretical_trash_cost=thtc)
        solver.set_point(row[COMPONENTS].to_numpy(dtype=float))
        flows = [float(np.sum(f.flow)) for f in solver.flows()]
        rows.append(dict(experimental_trash_cost=etc, theoretical_trash_cost=thtc, transported=sum(flows),
                         **{f"flow_{c}": f for c, f in zip(COMPONENTS, flows)}))
    out = output_path(csv_path)
    tmp = out + ".tmp"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out)
    return csv_path, len(rows), time.time() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-j", type=int, default=1, help="worker processes (one grid file per task)")
    parser.add_argument("-pattern", default="*", help="glob matched against the processing folder name")
    parser.add_argument("-fresh", action="store_true", help="recompute files that are already complete")
    args = parser.parse_args()

    paths = sorted(glob.glob(f"{RESULTS}/{args.pattern}/T2/grid_mixture_*/cutting_plane/*/grid_*.csv"))
    paths = [p for p in paths if not p.endswith("_transported.csv") and PATH_RE.search(p)]
    todo = [p for p in paths if args.fresh or not is_complete(p)]
    print(f"{len(paths)} grid files, {len(paths) - len(todo)} already done, {len(todo)} to compute", flush=True)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.j) as pool:
        futures = {pool.submit(process, p): p for p in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                path, n, dt = fut.result()
                print(f"[{k}/{len(todo)}] {n} points, {dt:.1f} s: {path}", flush=True)
            except Exception as exc:  # report and continue with the other files
                failed += 1
                print(f"[{k}/{len(todo)}] FAILED {futures[fut]}: {exc!r}", flush=True)
    print(f"done, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
