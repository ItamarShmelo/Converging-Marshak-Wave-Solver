"""Shared helpers of the tests."""
import numpy as np
import pytest

from converging_marshak_wave_solver import ConvergingMarshakWaveSolver
from examples import CASES, case_solver_with_stored_root


def dimensionless_solver(n, a, b):
    """A solver of the dimensionless problem dw/dt = x^(-a) d(x^(a-b) w^n dw/dx)/dx, without its root.

    A planar solver with beta = 1, alpha = n - 3, omega = 1, mu = 1 + a and lam = a - b - 1 has these n, a, b
    (up to rounding); the other parameters only set the units.
    """
    return ConvergingMarshakWaveSolver(geometry='planar', rho0=1., omega=1., g=1., alpha=n - 3., lam=a - b - 1.,
                                       f=1., beta=1., mu=1. + a, r_front=1., t_front=-1.)


def max_relative_error(values, reference):
    """The largest |values / reference - 1| where reference is nonzero."""
    values, reference = np.asarray(values), np.asarray(reference)
    mask = reference != 0.
    return np.max(np.abs(values[mask] / reference[mask] - 1.))


@pytest.fixture(scope='session')
def stored_root_solvers():
    """The solvers of the test cases with their stored roots, by name."""
    return {name: case_solver_with_stored_root(name) for name in CASES}
