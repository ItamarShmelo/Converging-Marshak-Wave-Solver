"""The closed-form fits of profile_fits."""
import numpy as np
import pytest

from examples import CASES
from profile_fits import V_fit, W_fit, fit_self_similar_profiles

# the fits are quoted with four significant digits, and are good to ~1.5% at worst
FIT_RTOL = 2e-2


@pytest.mark.parametrize('name', list(CASES))
def test_fits_match_profiles(name, stored_root_solvers):
    solver = stored_root_solvers[name]
    fits = fit_self_similar_profiles(solver)
    xi = np.linspace(1.01, 10., 2000)
    profiles = solver.calculate_self_similar_profiles(xi)
    assert np.max(np.abs(V_fit(xi, fits['V']) / profiles['V'] - 1.)) < FIT_RTOL
    assert np.max(np.abs(W_fit(xi, fits['W']) / profiles['W'] - 1.)) < FIT_RTOL


def test_fits_vanish_ahead_of_the_front(stored_root_solvers):
    fits = fit_self_similar_profiles(stored_root_solvers['test_3'])
    xi = np.linspace(0., 0.999, 20)
    assert np.all(V_fit(xi, fits['V']) == 0.)
    assert np.all(W_fit(xi, fits['W']) == 0.)
