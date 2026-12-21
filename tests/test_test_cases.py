"""delta of the test cases of the paper."""
import pytest

from examples import CASES, case_solver
from reference_data import TEST_CASE_DELTA, TEST_CASE_DELTA_PAPER

# delta changes by ~1e-9 from Z0 = -1e-6 to -1e-7 and from rtol = 1e-10 to 1e-12
DELTA_RTOL = 1e-8

# the paper prints delta of the test cases to six significant digits
PAPER_DELTA_DIGITS = 6


@pytest.fixture(scope='module')
def calculated_deltas():
    return {name: case_solver(name).setup_solver().delta for name in CASES}


@pytest.mark.parametrize('name', list(CASES))
def test_delta_matches_converged_value(name, calculated_deltas):
    delta, reference = calculated_deltas[name], TEST_CASE_DELTA[name]
    assert abs(delta / reference - 1.) < DELTA_RTOL, f"delta={delta!r}, reference={reference!r}"


@pytest.mark.parametrize('name', list(CASES))
def test_delta_matches_paper(name, calculated_deltas):
    delta, reference = calculated_deltas[name], TEST_CASE_DELTA_PAPER[name]
    assert float(f"{delta:.{PAPER_DELTA_DIGITS}g}") == reference, f"delta={delta!r}, paper={reference!r}"


@pytest.mark.parametrize('name', list(CASES))
def test_stored_root_is_converged_value(name):
    assert CASES[name]['stored_root']['delta'] == TEST_CASE_DELTA[name]


@pytest.mark.parametrize('name', list(CASES))
def test_front_series_is_tangent_to_trajectory(name):
    """A planar wave has delta = 1, so test the slope at A for nonplanar waves."""
    solver = case_solver(name)
    delta = CASES[name]['stored_root']['delta']
    slope, _ = solver._series_from_A(delta)

    def local_slope(Z):
        V = delta + slope * Z
        dZ, dV = solver.ode(0., (Z, V), delta)
        return dV / dZ

    # Extrapolate the ODE slope to Z = 0 to remove the linear truncation error.
    Z = -1.e-6
    assert 2. * local_slope(Z / 2.) - local_slope(Z) == pytest.approx(slope, rel=1.e-8)
