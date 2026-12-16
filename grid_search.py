"""Parallel, resumable grid search over experimental/theoretical trash costs.

Shared by run_grid.py, run_grid_gt.py, run_grid_with_noise.py and
run_mixture_2D_gaussian_filter.py. Each grid point is solved in a worker
process; results are written to a CSV as they complete, so a killed run keeps
its finished points and a rerun of the same command resumes from them.

Graceful stop: create the file STOP_GRID in the working directory (or the path
in $GRID_STOP_FILE), e.g. with `sh stop_grid.sh`. A running grid then starts no
new grid points, waits for the ones already running, writes the CSV and exits
with status 75. A grid script started while the file exists exits with status 75
at once, so a shell loop over several grids runs through its remaining
invocations without computing anything. Remove the file (`sh stop_grid.sh
-clear`) before the next run.
"""

from wnetdeconv.solver import DeconvSolver, ConstrainedSolver, MagnetsteinSolver
from wnet.distances import DistanceMetric

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import argparse
import csv
import os
import time

GRID_STEP = 0.005
GRID_VALUES = [i * 5 / 1000 for i in range(1, 21)]
SOLVERS = ["deconv", "constrained", "magnetstein"]

# Graceful stop (see the module docstring).
STOP_FILE = os.environ.get("GRID_STOP_FILE", "STOP_GRID")
STOP_EXIT_CODE = 75
# Seconds between checks for the stop file while no grid point completes.
STOP_POLL_SECONDS = 10


def stop_requested():
    return os.path.exists(STOP_FILE)

def dir_path(path):
    if os.path.isdir(path):
        return path
    raise argparse.ArgumentTypeError(f"data_path:{path} is not a valid path")

def res_path(path):
    if os.path.exists(path):
        if os.path.isdir(path):
            return path
        raise argparse.ArgumentTypeError(f"res_path:{path} is not a valid path")
    os.makedirs(path)
    return path

def solver_type(solver):
    if solver not in SOLVERS:
        raise argparse.ArgumentTypeError(
            "Invalid solver name. Available solvers: deconv, constrained, magnetstein")
    return solver

def scale_nucl_arg(value):
    """Parse -scale_nucl: "none" -> {}; "13C=10" -> {"13C": 10.0}; several as "13C=10,15N=10".

    Every position column whose name starts with a key is divided by its factor before the
    network is built (see utils.load_2d_spectrum).
    """
    if value.strip().lower() == "none":
        return {}
    scale = {}
    for item in value.split(","):
        nucl, sep, factor = item.partition("=")
        try:
            factor = float(factor)
        except ValueError:
            factor = None
        if not sep or not nucl.strip() or factor is None or factor <= 0:
            raise argparse.ArgumentTypeError(
                f"invalid -scale_nucl {value!r}: expected 'none' or NUCLEUS=FACTOR[,...], e.g. 13C=10")
        scale[nucl.strip()] = factor
    return scale


def scale_tag(scale_nucl):
    """Suffix recording the position scaling in a results folder name.

    "" for no scaling, so unscaled results keep their earlier paths;
    "_scale_13C_10" for {"13C": 10}.
    """
    return "".join(f"_scale_{nucl}_{factor:g}" for nucl, factor in sorted(scale_nucl.items()))


def grid_values(grid_max=None):
    """Trash-cost values for both axes of the grid.

    None -> GRID_VALUES (0.005 to 0.1); otherwise GRID_STEP to grid_max in steps of GRID_STEP.
    """
    if grid_max is None:
        return GRID_VALUES
    n = round(grid_max / GRID_STEP)
    if n < 1 or abs(n * GRID_STEP - grid_max) > 1e-9:
        raise SystemExit(f"-grid_max {grid_max} must be a positive multiple of {GRID_STEP}")
    return [i * 5 / 1000 for i in range(1, n + 1)]


def grid_tag(grid_max=None):
    """Suffix recording a non-default grid in a results folder name: "" or e.g. "_grid_0.2"."""
    return "" if grid_max is None else f"_grid_{grid_max:g}"


def add_scale_nucl_arg(parser):
    parser.add_argument("-scale_nucl", type=scale_nucl_arg, required=True,
                        help="Position scaling applied when loading the 2D spectra (required): "
                             "'none', or NUCLEUS=FACTOR to divide that axis, e.g. 13C=10. "
                             "A scaling other than 'none' is appended to the results folder name.")


def add_common_args(parser, scale_nucl=True):
    """Options every grid script accepts.

    `scale_nucl=False` leaves out -scale_nucl, for scripts that load 1D spectra.
    """
    if scale_nucl:
        add_scale_nucl_arg(parser)
    parser.add_argument("-md", type=float, default=0.1,
                        help="Value of `max_distance` for solver")
    parser.add_argument("-mpf", type=float, default=0.01,
                        help="Value of `max_peak_fraction` used in load_2d_spectra")
    parser.add_argument("-ct", action="store_true", default=False,
                        help="Optimize using cutting_plane")
    parser.add_argument("-p", type=float, default=1.0,
                        help="Wasserstein transport order (default 1.0) for wnetdeconv solvers")
    parser.add_argument("-j", type=int, default=os.cpu_count(),
                        help="Number of worker processes for the grid (default: number of CPUs)")
    parser.add_argument("-fresh", action="store_true", default=False,
                        help="Ignore results of an earlier run and recompute the whole grid "
                             "(default: resume, skipping grid points already in the CSV)")
    parser.add_argument("-max_trash_sum", type=float, default=None,
                        help="Skip grid points whose experimental + theoretical trash cost exceeds this "
                             "value (default: no limit)")
    parser.add_argument("-v", action="store_true", default=False,
                        help="Print additional information")


def write_csv_atomic(path, header, rows):
    """Write header + rows to a temporary file and move it over `path`, so an
    interruption leaves either the old file or the new one, never a partial one."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)

def read_finished_rows(path, header):
    """Return the complete rows of an earlier (possibly interrupted) run.

    A row cut off by a kill mid-write is dropped. Exits if the file was
    written with a different set of columns."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        try:
            old_header = next(reader)
        except StopIteration:
            return []
        if old_header != header:
            raise SystemExit(
                f"{path} has columns {old_header}, expected {header}. "
                f"Move it away or rerun with -fresh to overwrite it."
            )
        rows = []
        for row in reader:
            if len(row) != len(header):
                continue
            try:
                parsed = ([float(row[0]), float(row[1])]
                          + [float(v) for v in row[2:-3]]
                          + [row[-3] == "True", row[-2], float(row[-1])])
            except ValueError:
                continue
            rows.append(parsed)
    return rows

# Workers 

# Per-worker state, set once by _init_worker so the spectra are transferred
# once per worker rather than once per grid point.
_W = {}

def _init_worker(components, mixture, solver, md, p, ct):
    _W.update(components=components, mixture=mixture,
              solver=solver, md=md, p=p, ct=ct)


def _solve(mtd, mtd_th):
    common = dict(empirical_spectrum=_W["mixture"],
                  theoretical_spectra=_W["components"],
                  distance=DistanceMetric.LINF,
                  p=_W["p"])

    if _W["solver"] == "constrained":
        solver = ConstrainedSolver(**common,
                                   max_distance=_W["md"],
                                   experimental_trash_cost=mtd,
                                   theoretical_trash_cost=mtd_th)
    elif _W["solver"] == "magnetstein":
        solver = MagnetsteinSolver(**common, MTD=mtd, MTD_th=mtd_th)
    else:
        solver = DeconvSolver(**common,
                              max_distance=_W["md"],
                              experimental_trash_cost=mtd,
                              theoretical_trash_cost=mtd_th)

    t = time.time()
    result = solver.optimize_cutting_plane() if _W["ct"] else solver.optimize()
    opt_time = time.time() - t

    return (mtd, mtd_th, [float(r) for r in result.x], float(result.fun),
            bool(result.success), str(result.message), opt_time)

# Driver

def run_grid(components, mixture, csv_path, solver, md, p, ct,
             n_workers, fresh=False, grid_values=GRID_VALUES, max_trash_sum=None):
    """Solve every (experimental, theoretical) trash-cost pair and write a CSV.

    Columns: experimental_trash_cost, theoretical_trash_cost, one proportion
    per component, cost, success, message, optimization_time (seconds spent in
    the optimizer, excluding solver construction). Rows are sorted by the two
    trash costs. Unless `fresh` is set, grid points already in `csv_path` are
    kept and skipped.

    If `max_trash_sum` is given, pairs with experimental + theoretical trash
    cost above it are skipped (a relative tolerance of 1e-9 absorbs rounding
    of the grid values). Rows for such pairs already in `csv_path` are kept.

    At most `n_workers` grid points are submitted at a time, so that a stop
    request (STOP_FILE exists) leaves only the running points to finish; the
    run then raises SystemExit(STOP_EXIT_CODE) after writing the CSV.
    """
    if stop_requested():
        print(f"Stop requested ({os.path.abspath(STOP_FILE)} exists): {csv_path} not started. "
              f"Remove the file (sh stop_grid.sh -clear) to run.")
        raise SystemExit(STOP_EXIT_CODE)
    n_workers = n_workers or os.cpu_count()

    labels = [s.label for s in components]
    header = (["experimental_trash_cost", "theoretical_trash_cost"] + labels
              + ["cost", "success", "message", "optimization_time"])

    full_grid = [(a, b) for a in grid_values for b in grid_values]
    grid = full_grid
    if max_trash_sum is not None:
        grid = [(a, b) for a, b in full_grid if a + b <= max_trash_sum * (1 + 1e-9)]
        print(f"max_trash_sum={max_trash_sum}: skipping {len(full_grid) - len(grid)} of "
              f"{len(full_grid)} grid points")
    # Large trash costs take longest; submitting them first avoids a long tail at the end.
    grid.sort(key=lambda c: c[0] + c[1], reverse=True)
    n_total = len(grid)

    rows = []
    if not fresh and os.path.exists(csv_path):
        grid_keys = set(full_grid)
        rows = [r for r in read_finished_rows(csv_path, header) if (r[0], r[1]) in grid_keys]
        done = {(r[0], r[1]) for r in rows}
        grid = [c for c in grid if c not in done]
        print(f"Resuming {csv_path}: {len(done)} grid points already done, {len(grid)} to go")
    # Start from a clean file holding only complete rows (drops a row cut off by a kill).
    write_csv_atomic(csv_path, header, rows)

    t_start = time.time()
    n_done = 0
    stopped = False
    # Rows are appended and flushed as they complete, so a killed job keeps
    # every finished point; the file is rewritten in grid order at the end.
    if grid:
        with open(csv_path, "a", newline="") as res_out, \
             ProcessPoolExecutor(max_workers=n_workers,
                                 initializer=_init_worker,
                                 initargs=(components, mixture, solver, md, p, ct)) as ex:
            writer = csv.writer(res_out)
            # Points are submitted one per free worker, in grid order. Submitting
            # all of them up front would hand queued points to the workers as soon
            # as they free up, and a stop could then only cancel or lose work.
            queue = iter(grid)
            running = set()
            for mtd, mtd_th in queue:
                running.add(ex.submit(_solve, mtd, mtd_th))
                if len(running) == n_workers:
                    break
            while running:
                finished, running = wait(running, timeout=STOP_POLL_SECONDS,
                                         return_when=FIRST_COMPLETED)
                for fut in finished:
                    mtd, mtd_th, x, fun, success, message, opt_time = fut.result()
                    row = [mtd, mtd_th, *x, fun, success, message, opt_time]
                    rows.append(row)
                    writer.writerow(row)
                    res_out.flush()
                    os.fsync(res_out.fileno())
                    n_done += 1
                    print(f"[{n_done}/{len(grid)}] solver: {solver}, experimental_trash_cost={mtd:4.3f}, "
                          f"theoretical_trash_cost={mtd_th:4.3f}, optimum: {x}, cost: {fun:8.6f}, "
                          f"time: {opt_time:.2f} s")
                if not stopped and stop_requested():
                    stopped = True
                    print(f"Stop requested ({os.path.abspath(STOP_FILE)} exists): starting no new "
                          f"grid points, waiting for the {len(running)} still running", flush=True)
                if not stopped:
                    for _ in range(n_workers - len(running)):
                        nxt = next(queue, None)
                        if nxt is None:
                            break
                        running.add(ex.submit(_solve, *nxt))

    rows.sort(key=lambda r: (r[0], r[1]))
    write_csv_atomic(csv_path, header, rows)

    print(f"\nComputed {n_done} of {n_total} grid points in {time.time() - t_start:.1f} s "
          f"with {n_workers} workers")
    print(f"Results written to {csv_path}")
    if stopped:
        print(f"Stopped on request with {len(grid) - n_done} grid points left; "
              f"rerun the same command to resume.")
        raise SystemExit(STOP_EXIT_CODE)
