"""The physical solution: the cold medium, the front, xi_max and the boundary temperatures."""
import numpy as np
import pytest

from conftest import dimensionless_solver
from converging_marshak_wave_solver import MarshakBoundaryCondition
from examples import CASES, T_END
from profile_fits import temperature_scale


@pytest.mark.parametrize('name', list(CASES))
def test_front_is_at_r_front_at_t_front(name, stored_root_solvers):
    solver = stored_root_solvers[name]
    assert abs(solver.front_radius(solver.t_front) / solver.r_front - 1.) < 1e-12
    assert abs(solver.time_at_front_radius(solver.r_front) / solver.t_front - 1.) < 1e-12


@pytest.mark.parametrize('name', list(CASES))
def test_cold_ahead_of_the_front(name, stored_root_solvers):
    solver = stored_root_solvers[name]
    r = np.linspace(0., 0.999 * solver.front_radius(T_END), 50)
    solution = solver.solve(r, T_END)
    for key in ('energy_density', 'temperature', 'radiation_flux'):
        assert np.all(solution[key] == 0.), key


@pytest.mark.parametrize('name', list(CASES))
def test_nan_beyond_xi_max(name, stored_root_solvers):
    solver = stored_root_solvers[name]
    r = np.array([1.01, 2.]) * solver.xi_max * solver.front_radius(T_END)
    assert np.all(np.isnan(solver.solve(r, T_END)['temperature']))


@pytest.mark.parametrize('name', list(CASES))
def test_surface_temperature_is_temperature_scale_times_W(name, stored_root_solvers):
    solver = stored_root_solvers[name]
    R = CASES[name]['R']
    for t in np.linspace(0.9 * solver.time_at_front_radius(R), T_END, 7):
        W = solver.calculate_self_similar_profiles([solver.xi_R(R, t)])['W'][0]
        T_s = temperature_scale(solver, t) * W ** (1. / solver.beta)
        assert abs(MarshakBoundaryCondition(solver).surface_temperature(R, t) / T_s - 1.) < 1e-12


@pytest.mark.parametrize('name', list(CASES))
def test_bath_temperature_matches_closed_form(name, stored_root_solvers):
    solver = stored_root_solvers[name]
    boundary = MarshakBoundaryCondition(solver)
    R = CASES[name]['R']
    for t in np.linspace(0.9 * solver.time_at_front_radius(R), T_END, 7):
        closed_form = ((1. + boundary.C * abs(t) ** boundary.gamma * boundary.Lambda(solver.xi_R(R, t))[0]) ** 0.25
                       * boundary.surface_temperature(R, t))
        assert abs(boundary.bath_temperature(R, t) / closed_form - 1.) < 1e-12


def test_boundary_condition_needs_the_root():
    with pytest.raises(ValueError, match='setup_solver'):
        MarshakBoundaryCondition(dimensionless_solver(2.5, 0., 0.))
