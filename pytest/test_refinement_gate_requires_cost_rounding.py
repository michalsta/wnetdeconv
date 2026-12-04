"""The precision-refinement gate must not pass when wnet omits cost_rounding_error.

The gate keeps a refinement only if wnet's cost_rounding_error stays within a
fidelity bound. A wnet whose dual_cut() does not report that value (e.g. wnet
1.5.0) used to be read as 0, so every refinement was accepted and fine 1-D grids
lost their cost grid. Here the key is removed from dual_cut() so the test runs
on any wnet.
"""
import numpy as np
import pytest

from wnet.distances import DistanceMetric
from wnetdeconv import DeconvSolver, Spectrum_1D


def nmr_mixture(n_grid=2000, n_comp=3, peaks_per_comp=15, seed=11):
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 10.0, n_grid)
    comps = []
    for _ in range(n_comp):
        y = np.zeros(n_grid)
        for _ in range(peaks_per_comp):
            c = rng.uniform(0.3, 9.7)
            w = rng.uniform(0.01, 0.03)
            y += rng.uniform(0.3, 1.0) * w**2 / ((x - c) ** 2 + w**2)
        comps.append(y / y.sum())
    true_w = rng.dirichlet(np.ones(n_comp))
    mix = sum(wk * ck for wk, ck in zip(true_w, comps))
    mix = np.interp(x, x + 0.01, mix) + np.abs(rng.normal(0, 2e-7, n_grid))
    return x, mix / mix.sum(), comps, true_w


def make_solver():
    x, mix, comps, true_w = nmr_mixture()
    solver = DeconvSolver(Spectrum_1D(x, mix), [Spectrum_1D(x, c) for c in comps],
                          DistanceMetric.L1, 0.05,
                          experimental_trash_cost=0.05, theoretical_trash_cost=0.05)
    return solver, true_w


def strip_cost_rounding(solver):
    """Make solver.graph.dual_cut() look like a wnet without cost terms."""
    original = solver.graph.dual_cut

    def dual_cut(*args, **kwargs):
        cut = dict(original(*args, **kwargs))
        for key in ("cost_rounding_error", "cost_round_up_ratio", "cost_lower_slack"):
            cut.pop(key, None)
        return cut

    solver.graph.dual_cut = dual_cut


def test_this_case_refines_when_gated():
    """Guard: the case below must actually reach a refinement, or the next test
    would pass without exercising the gate."""
    solver, _ = make_solver()
    strip_cost_rounding(solver)
    with pytest.warns(RuntimeWarning, match="cost_rounding_error"):
        solver.optimize_cutting_plane()


def test_missing_cost_rounding_error_blocks_refinement():
    solver, true_w = make_solver()
    sf_before = solver.sf_intensity
    strip_cost_rounding(solver)
    with pytest.warns(RuntimeWarning, match="cost_rounding_error"):
        result = solver.optimize_cutting_plane()
    assert result.n_precision_refinements == 0
    assert result.status == "precision_limit"
    assert not result.success
    # The rejected refinement was undone.
    assert solver.sf_intensity == sf_before
    assert np.isfinite(result.fun)


def test_real_cost_certificate_requires_cost_rounding_error():
    solver, true_w = make_solver()
    strip_cost_rounding(solver)
    solver.real_cost_certificate = True
    solver.set_point(true_w)
    with pytest.raises(RuntimeError, match="cost_rounding_error"):
        solver._certificate()
