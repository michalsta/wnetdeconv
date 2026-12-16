"""Simulated 2D mixtures with Gaussian noise added on the full spectral grid.

The mixture is built from the raw (unprocessed) Mnova grid exports of the components, noise is
added to every grid point, and the noisy mixture then goes through the same preprocessing as the
components (preprocess.process_columns). max_peak_fraction is applied to the processed mixture as a
whole, as for a measured mixture, and to each processed component relative to its own maximum.

Steps for mixture seed s, noise seed n and SNR:

1. Raw components r_k (all on one common grid) are read from `raw_path`, sorted by file name.
2. Proportions w are drawn as in utils.generate_mixture_from_components: rng(s).random(K),
   divided by their sum.
3. Each component is processed without noise; T_k is the total intensity of the processed
   component on the full grid (before max_peak_fraction). The mixture grid is sum_k w_k r_k / T_k,
   so that, where processing is linear, the processed noiseless mixture equals
   sum_k w_k * (processed r_k normalised to 1), the definition used for the ground truth.
4. Noise with sigma = max(mixture intensity) / SNR is added to every grid point
   (preprocess.add_gaussian_noise, seeded with (n, "simulated_mixture_seed_{s}")); with
   processing "abs" the absolute value is taken before the noise is added.
5. The noisy mixture is processed, cut with max_peak_fraction relative to its own maximum and
   normalised. Components are processed without noise, cut relative to their own maxima and
   normalised.

SNR None means no noise: the noiseless control, which measures the error caused by the processing
and the max_peak_fraction cut alone.
"""
import json
import os
from glob import glob

import numpy as np
import pandas as pd

from wnetdeconv.spectrum import Spectrum
from preprocess import read_mnova_grid, parse_processing, process_columns


def simulated_names(seed):
    """File names of the simulated mixture and its ground truth for a mixture seed."""
    if seed == 0:
        return "simulated_mixture.csv", "simulated_gt.csv"
    return f"simulated_mixture_{seed}.csv", f"simulated_gt_{seed}.csv"


def mixture_proportions(seed, n):
    """Random proportions as drawn by utils.generate_mixture_from_components."""
    rng = np.random.default_rng(seed)
    proportions = rng.random(n)
    return proportions / proportions.sum()


def _check_mnova_grid(path):
    opener = __import__("gzip").open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        first_line = f.readline()
    if "\t" not in first_line:
        raise ValueError(
            f"{path} is not a Mnova grid export (no tab in the header line). The full-grid noise pipeline "
            f"needs the raw component grids, e.g. Data/<dataset>/2D/components; preprocessed components "
            f"are used only with -legacy.")


def grid_columns(index, columns, values):
    """Columns format (13C, 1H, i) of a grid, in the row order of preprocess.grid_to_columns."""
    return pd.DataFrame({
        "13C": np.repeat(np.asarray(index, dtype=float), len(columns)),
        "1H": np.tile(np.asarray(columns, dtype=float), len(index)),
        "i": np.asarray(values, dtype=float).ravel(),
    })


class EmptySpectrumError(ValueError):
    """No intensity left after processing and the max_peak_fraction cut."""


def to_spectrum(df, label, max_peak_fraction, scale_nucl):
    """Normalised Spectrum from a processed columns DataFrame, cut as load_2d_spectrum does."""
    if max_peak_fraction and len(df):
        df = df[df["i"] > df["i"].max() * max_peak_fraction]
    if len(df) == 0 or df["i"].sum() <= 0:
        raise EmptySpectrumError(f"{label}: no points left after processing and the max_peak_fraction cut")
    positions = np.vstack([df["13C"].to_numpy(dtype=float), df["1H"].to_numpy(dtype=float)])
    for axis, nucl in enumerate(["13C", "1H"]):
        if nucl in scale_nucl:
            positions[axis] = positions[axis] / scale_nucl[nucl]
    return Spectrum(positions=positions, intensities=df["i"].to_numpy(dtype=float), label=label).normalized()


class FullGridSimulation:
    """Components and noiseless mixture grid for one dataset, processing and mixture seed."""

    def __init__(self, raw_path, processing, seed, max_peak_fraction, scale_nucl, verbose=False):
        self.raw_path = raw_path
        self.processing = processing
        self.method, self.threshold = parse_processing(processing)
        self.seed = seed
        self.max_peak_fraction = max_peak_fraction
        self.scale_nucl = scale_nucl
        self.mixture_label = f"simulated_mixture_seed_{seed}"

        paths = sorted(p for p in glob(os.path.join(raw_path, "*"))
                       if os.path.isfile(p) and not os.path.basename(p).startswith("."))
        if not paths:
            raise ValueError(f"no component files in {raw_path}")
        for path in paths:
            _check_mnova_grid(path)
        self.labels = [os.path.basename(p).split(".")[0] for p in paths]

        grids = [read_mnova_grid(p) for p in paths]
        index, columns = grids[0].index, grids[0].columns
        for path, g in zip(paths, grids):
            if not (np.array_equal(g.index, index) and np.array_equal(g.columns, columns)):
                raise ValueError(f"{path} is not on the same grid as {paths[0]}")

        self.proportions = mixture_proportions(seed, len(paths))

        self.components = []
        totals = []
        for label, g in zip(self.labels, grids):
            processed, _ = process_columns(grid_columns(index, columns, g.to_numpy()), self.method,
                                           noise_threshold_sigma=self.threshold)
            total = float(processed["i"].sum())
            if total <= 0:
                raise ValueError(f"{label}: no intensity left after processing {processing!r}")
            totals.append(total)
            self.components.append(to_spectrum(processed, label, max_peak_fraction, scale_nucl))
        self.totals = totals

        mixture = sum(w * g.to_numpy(dtype=float) / t for w, g, t in zip(self.proportions, grids, totals))
        if self.method != "abs" and -mixture.min() > mixture.max():
            raise ValueError(
                f"the raw mixture of {raw_path} is dominated by negative intensities (min {mixture.min():.4g}, "
                f"max {mixture.max():.4g}); noise scaled to the positive maximum would be far weaker than the "
                f"signal. Use processing 'abs' or do not simulate noise for this dataset.")
        self.mixture = grid_columns(index, columns, mixture)
        if verbose:
            print(f"raw components {raw_path}: {len(paths)} on a {len(index)} x {len(columns)} grid")
            print(f"processing {processing}, proportions {dict(zip(self.labels, self.proportions.round(6)))}")
            print("points per component after max_peak_fraction",
                  {s.label: s.positions.shape[1] for s in self.components})

    def ground_truth(self):
        return pd.DataFrame([self.proportions], columns=self.labels)

    def noisy_mixture(self, snr, noise_seed):
        """(normalised Spectrum, noise sigma) of the processed mixture; snr None = no noise."""
        processed, sigma = process_columns(self.mixture, self.method, noise_threshold_sigma=self.threshold,
                                           noise_snr=snr, noise_seed=noise_seed, label=self.mixture_label)
        return to_spectrum(processed, self.mixture_label, self.max_peak_fraction, self.scale_nucl), sigma

    def write_metadata(self, folder, **extra):
        """simulated_gt.csv and simulation.json in a results folder."""
        self.ground_truth().to_csv(os.path.join(folder, "simulated_gt.csv"), index=False)
        meta = dict(pipeline="full_grid", raw_path=self.raw_path, processing=self.processing,
                    mixture_seed=self.seed, max_peak_fraction=self.max_peak_fraction,
                    scale_nucl=self.scale_nucl, labels=self.labels,
                    proportions=[float(p) for p in self.proportions],
                    processed_component_totals=self.totals, **extra)
        with open(os.path.join(folder, "simulation.json"), "w") as f:
            json.dump(meta, f, indent=1)
