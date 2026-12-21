"""Invalid input raises ValueError."""
import numpy as np
import pytest

from converging_marshak_wave_solver import ConvergingMarshakWaveSolver
from examples import CASES, T_END, case_solver


def parameters(**overrides):
    return dict(CASES['test_1']['parameters'], **overrides)


@pytest.mark.parametrize('geometry', ['spherical', 'cylindrical', 'planar', 1, 2, 3])
def test_named_and_numbered_geometries_are_accepted(geometry):
    ConvergingMarshakWaveSolver(**parameters(geometry=geometry))


@pytest.mark.parametrize('geometry', ['spherica', 0, 4, 2.5])
def test_other_geometries_are_rejected(geometry):
    with pytest.raises(ValueError, match='geometry'):
        ConvergingMarshakWaveSolver(**parameters(geometry=geometry))


@pytest.mark.parametrize('name, value', [('rho0', 0.), ('g', -1.), ('f', 0.), ('beta', -1.), ('r_front', 0.),
                                         ('t_front', 0.), ('t_front', 1e-9)])
def test_invalid_parameters_are_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        ConvergingMarshakWaveSolver(**parameters(**{name: value}))


def test_nonpositive_n_is_rejected():
    with pytest.raises(ValueError, match='n'):
        ConvergingMarshakWaveSolver(**parameters(alpha=-3., beta=1.))


def test_root_must_be_set_first():
    solver = case_solver('test_1')
    with pytest.raises(ValueError, match='setup_solver'):
        solver.solve(np.linspace(0., 1e-3, 5), T_END)
    with pytest.raises(ValueError, match='setup_solver'):
        solver.calculate_self_similar_profiles([1., 2.])


def test_invalid_times_and_radii_are_rejected(stored_root_solvers):
    solver = stored_root_solvers['test_1']
    with pytest.raises(ValueError, match='t must be negative'):
        solver.solve([1e-4], 0.)
    with pytest.raises(ValueError, match='xi'):
        solver.calculate_self_similar_profiles([-1., 2.])
    with pytest.raises(ValueError, match='1d'):
        solver.calculate_self_similar_profiles([[1., 2.]])
    with pytest.raises(ValueError, match='Z0'):
        case_solver('test_1').setup_solver(Z0=1e-6)
