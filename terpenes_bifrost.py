"""Shared data for comparing the terpenes 2D results with the bifrost paper.

The paper (Data/data_terpenes/bifrost.pdf) reports, for the real HSQC mixtures,
the element-wise relative error (A_hat - A) / A * 100 of the estimated mixing
matrix (Table 10, wavelet-based BC-VMFB, lambda = 10 sigma). Before computing it,
each column of A_hat (one compound over the five solutions) was rescaled so that
its sum equals the sum of the true column: reconstructing A_hat = A * (1 + e)
from Tables 2, 7 and 10 gives column-sum ratios of 1.0000 for every compound,
while the row sums deviate by up to 12 %.

Used by terpenes_bifrost_relative_error.py, terpenes_bifrost_fractions.py and
Notebooks/Terpenes_bifrost_comparison.ipynb (which also uses the Amari index
functions at the end of this module).
"""

from glob import glob

import numpy as np
import pandas as pd
import scipy.io as sio

from plot_terpenes_parity import COMPONENTS, LABELS, MAT_COLUMNS, MAT_PATH, component_masses

# Table 10 of the paper, in percent. Rows: solutions 1-5. Columns in the paper's
# order: limonene, nerol, alpha-terpinolene, beta-caryophyllene.
_TABLE10_PAPER_ORDER = np.array([
    [-0.39, 3.16, -7.02, 9.53],
    [-8.56, -3.43, -2.66, 10.90],
    [5.84, 8.42, 2.94, 6.68],
    [5.74, -14.40, 3.47, -12.84],
    [-3.65, -6.89, 0.03, -11.00],
])
_PAPER_ORDER = ["limonene", "nerol", "alpha_terpinolene", "beta_caryophyllene"]

# Same table with columns in COMPONENTS order.
BIFROST_TABLE10 = _TABLE10_PAPER_ORDER[:, [_PAPER_ORDER.index(c) for c in COMPONENTS]]

SOLVERS = ["deconv", "magnetstein"]
GRID_KEYS = ["experimental_trash_cost", "theoretical_trash_cost"]


def mixing_matrix():
    """True concentrations (mM), shape (5 solutions, 4 compounds), COMPONENTS order."""
    return sio.loadmat(MAT_PATH)["A"][:, MAT_COLUMNS]


def bifrost_estimate():
    """A_hat of the paper, reconstructed from Table 10 (mM, column-normalised)."""
    return mixing_matrix() * (1 + BIFROST_TABLE10 / 100)


def mixture_masses(k, mpf):
    """Total intensity of each mixture spectrum, after the same max_peak_fraction cut as the runs."""
    masses = []
    for n in range(1, mixing_matrix().shape[0] + 1):
        df = pd.read_csv(f"Data/Terpenes/2D_clipped_thr_{k}/mixture_{n}.csv.gz")
        if mpf:
            df = df[df.i > df.i.max() * mpf]
        masses.append(df.i.sum())
    return np.array(masses)


def load_grid(results, k, mpf, solver):
    """Normalised proportions w for every mixture and grid point.

    Returns an array of shape (grid points, 5 solutions, 4 compounds) and the grid
    keys; only grid points present for all five mixtures are kept.
    """
    frames = []
    n_mix = mixing_matrix().shape[0]
    for n in range(1, n_mix + 1):
        pattern = (f"{results}/Terpenes/2D_clipped_thr_{k}/T2/grid_mixture_{n}/cutting_plane/"
                   f"max_peak_{float(mpf)}_md_0.1_p_1_{solver}/grid_{solver}.csv")
        paths = glob(pattern)
        if not paths:
            raise SystemExit(f"missing results: {pattern}")
        df = pd.read_csv(paths[0])[GRID_KEYS + COMPONENTS]
        frames.append(df.set_index(GRID_KEYS))
    common = frames[0].index
    for df in frames[1:]:
        common = common.intersection(df.index)
    if len(common) == 0:
        raise SystemExit(f"{solver}: no grid point is shared by all mixtures")
    w = np.stack([df.loc[common, COMPONENTS].to_numpy() for df in frames], axis=1)
    return w / w.sum(axis=2, keepdims=True), common


def concentration_fractions(w, k, mpf):
    """Convert signal fractions w to molar fractions using the component intensities."""
    c = w / component_masses(k, mpf)
    return c / c.sum(axis=-1, keepdims=True)


def amari_index(A, A_hat):
    """Amari index of A_hat against A, as defined in the bifrost paper (eq. 7).

    G = pinv(A) @ A_hat; the index is 0 when G is a scaled permutation matrix and at
    most 1. It is invariant to reordering the columns of A_hat. It is 0 for any
    rescaling of the columns of the exact A, but for an inexact A_hat its value
    depends on the column scales (see amari_index_best_scale).
    """
    G = np.abs(np.linalg.pinv(A) @ A_hat)
    m = G.shape[0]
    rows = (G.sum(axis=1) / G.max(axis=1)).sum()
    cols = (G.sum(axis=0) / G.max(axis=0)).sum()
    return (rows + cols - 2 * m) / (2 * m * (m - 1))


def amari_index_best_scale(A, A_hat, starts=(0.0, 0.3, -0.3)):
    """Minimum of the Amari index over positive rescalings of the columns of A_hat.

    The first column scale is fixed (the index is invariant to a common factor);
    the others are optimised in log space with Nelder-Mead from several starts.
    Returns (index, column scales).
    """
    from scipy.optimize import minimize

    P = np.linalg.pinv(A)
    G0 = P @ A_hat
    m = G0.shape[1]

    def index(z):
        G = np.abs(G0 * np.exp(np.r_[0.0, z])[None, :])
        rows = (G.sum(axis=1) / G.max(axis=1)).sum()
        cols = (G.sum(axis=0) / G.max(axis=0)).sum()
        return (rows + cols - 2 * m) / (2 * m * (m - 1))

    best = min((minimize(index, np.full(m - 1, s), method="Nelder-Mead",
                         options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000)) for s in starts),
               key=lambda r: r.fun)
    return best.fun, np.exp(np.r_[0.0, best.x])
