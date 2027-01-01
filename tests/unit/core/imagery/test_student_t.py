"""Student's t two-sided p, checked against closed forms and printed tables."""

import math

import numpy as np
import pytest

from groundshift.core.imagery.student_t import two_sided_p


class TestClosedForms:
    # With 1 degree of freedom t is Cauchy, and with 2 its distribution has a
    # closed form too: each p is exact, not a table's rounding.
    # A t near 0 puts x = df / (df + t²) near 1, where the fraction must be read
    # from the other side: read directly it gives 0.06 for t = 0.0001, not 0.99994.
    @pytest.mark.parametrize("t", [0.0001, 0.001, 0.1, 0.5, 1.0, 3.0, 12.706, 60.0])
    def test_one_degree_of_freedom(self, t):
        expected = 1 - 2 * math.atan(t) / math.pi
        assert two_sided_p(np.array(t), np.array(1.0)) == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("t", [0.1, 0.5, 1.0, 2.0, 4.303, 30.0])
    def test_two_degrees_of_freedom(self, t):
        expected = 1 - t / math.sqrt(2 + t * t)
        assert two_sided_p(np.array(t), np.array(2.0)) == pytest.approx(expected, rel=1e-9)

    def test_the_sign_does_not_matter(self):
        assert two_sided_p(np.array(-2.0), np.array(2.0)) == pytest.approx(
            two_sided_p(np.array(2.0), np.array(2.0))
        )


class TestTables:
    # Two-sided 5% points (NIST/SEMATECH e-Handbook of Statistical Methods,
    # 1.3.6.7.2, upper critical values at 0.975), given to three decimals there.
    @pytest.mark.parametrize("df, t", [(5, 2.571), (10, 2.228), (20, 2.086), (37, 2.026)])
    def test_the_five_percent_points(self, df, t):
        assert two_sided_p(np.array(t), np.array(float(df))) == pytest.approx(0.05, abs=2e-4)

    def test_near_one_the_fraction_is_read_from_the_other_side(self):
        # x = df / (df + t²) close to 1: the continued fraction converges only from
        # the other side, I_x(a, b) = 1 - I_{1-x}(b, a). The normal's p at 0.5.
        p = two_sided_p(np.array(0.5), np.array(1e6))
        assert p == pytest.approx(math.erfc(0.5 / math.sqrt(2)), abs=1e-6)

    def test_many_degrees_of_freedom_are_the_normal(self):
        assert two_sided_p(np.array(1.959964), np.array(1e7)) == pytest.approx(0.05, abs=1e-6)


class TestEdges:
    def test_no_t_is_p_one(self):
        assert two_sided_p(np.array(0.0), np.array(10.0)) == pytest.approx(1.0)

    def test_an_endless_t_is_p_zero(self):
        assert two_sided_p(np.array(np.inf), np.array(10.0)) == 0.0

    def test_a_missing_t_stays_missing(self):
        assert np.isnan(two_sided_p(np.array(np.nan), np.array(10.0)))

    def test_no_degrees_of_freedom_has_no_p(self):
        assert np.isnan(two_sided_p(np.array(2.0), np.array(0.0)))

    def test_arrays_cell_by_cell(self):
        p = two_sided_p(np.array([[1.0, 2.0], [0.0, np.nan]]), np.array([[1.0, 2.0], [5.0, 5.0]]))
        assert p.shape == (2, 2)
        assert p[0, 0] == pytest.approx(0.5)
        assert p[0, 1] == pytest.approx(1 - 2 / math.sqrt(6))
        assert p[1, 0] == pytest.approx(1.0)
        assert np.isnan(p[1, 1])
