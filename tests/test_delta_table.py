"""The table of delta(n, a, b) of the paper (slow: 286 values of delta, about 6 minutes)."""
import math

import pytest

from conftest import dimensionless_solver
from reference_data import DELTA_TABLE, DELTA_TABLE_AB

# the paper prints the table to five significant digits: delta must round to the printed value, up to a margin
# for the last digit of a value that lies next to a rounding boundary
TABLE_DIGITS = 5
ROUNDING_MARGIN = 1e-3


@pytest.mark.slow
@pytest.mark.parametrize('n, a, b, paper', [pytest.param(n, a, b, paper, id=f'n={n:g},a={a:g},b={b:g}')
                                            for n, row in DELTA_TABLE.items()
                                            for (a, b), paper in zip(DELTA_TABLE_AB, row)])
def test_delta_matches_paper_table(n, a, b, paper):
    delta = dimensionless_solver(n, a, b)._find_delta(-1e-6)
    half_unit = 0.5 * 10. ** (math.floor(math.log10(paper)) - TABLE_DIGITS + 1)
    assert abs(delta - paper) <= (1. + ROUNDING_MARGIN) * half_unit, f"delta={delta!r}, paper={paper!r}"
