"""The planar homogeneous problem a = b = 0 has the exact solution delta = 1, V = 1 / xi, W = (n (xi - 1))^(1/n)."""
import numpy as np
import pytest

from conftest import dimensionless_solver, max_relative_error

# the profiles are the dense solutions of the trajectories (rtol 1e-10), and the series of A next to the front;
# they are within ~1e-8 of the exact solution
PROFILE_RTOL = 1e-7


@pytest.mark.parametrize('n', [1., 2.5, 4.5])
def test_planar_delta_is_one(n):
    solver = dimensionless_solver(n, 0., 0.).setup_solver()
    assert abs(solver.delta - 1.) < 1e-8, f"delta={solver.delta!r}"


@pytest.mark.parametrize('n', [1., 2.5, 4.5])
def test_planar_profiles_match_exact_solution(n):
    solver = dimensionless_solver(n, 0., 0.).setup_solver()
    # from the series next to the front (xi - 1 < ~1e-6 / n) to far along the trajectory from O
    xi = np.concatenate([1. + np.geomspace(1e-9, 1e-2, 300), np.linspace(1.01, 10., 2000), np.geomspace(10., 1e4, 300)])
    profiles = solver.calculate_self_similar_profiles(xi)
    assert max_relative_error(profiles['V'], 1. / xi) < PROFILE_RTOL
    assert max_relative_error(profiles['W'], (n * (xi - 1.)) ** (1. / n)) < PROFILE_RTOL
