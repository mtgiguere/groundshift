"""Landsat's sensors compared where they overlap (scripts/check_landsat_sensors.py)."""

import numpy as np
import pytest

from scripts.check_landsat_sensors import fit, paired


def _kept(records):
    """Kept scenes as download_landsat.py writes them, from (cell, ndvi, platform)
    records, one scene per record; red is 0.1 and nir makes the NDVI."""
    cells = np.array([r[0] for r in records])
    ndvi = np.array([r[1] for r in records])
    red = np.full(ndvi.size, 0.1)
    return {
        "cells": cells,
        "red": red,
        "nir": red * (1 + ndvi) / (1 - ndvi),
        "scene": np.arange(ndvi.size),
        "platforms": np.array([r[2] for r in records]),
    }


class TestPairing:
    def test_each_sensors_median_where_both_saw_the_cell_often_enough(self):
        kept = _kept(
            [(0, v, "landsat-5") for v in (0.2, 0.3, 0.4)]
            + [(0, v, "landsat-7") for v in (0.35, 0.45, 0.4)]
            + [(1, v, "landsat-5") for v in (0.2, 0.3, 0.4)]
            + [(1, v, "landsat-7") for v in (0.3, 0.4)]  # two ETM+ scenes: too few
            + [(2, v, "landsat-4") for v in (0.2, 0.3, 0.4)]  # TM only
        )
        x, y = paired(kept, "TM", "ETM+", min_scenes=3)
        np.testing.assert_allclose(x, [0.3])
        np.testing.assert_allclose(y, [0.4])

    def test_landsat_8_and_9_are_both_oli(self):
        kept = _kept(
            [(0, v, "landsat-7") for v in (0.3, 0.3, 0.3)]
            + [(0, v, p) for v, p in ((0.3, "landsat-8"), (0.4, "landsat-9"), (0.5, "landsat-8"))]
        )
        x, y = paired(kept, "ETM+", "OLI", min_scenes=3)
        np.testing.assert_allclose(y, [0.4])

    def test_cells_beyond_zero_to_one_are_left_out_as_roy_et_al_did(self):
        kept = _kept(
            [(0, v, "landsat-7") for v in (-0.3, -0.3, -0.3)]
            + [(0, v, "landsat-8") for v in (-0.2, -0.2, -0.2)]
        )
        x, _ = paired(kept, "ETM+", "OLI", min_scenes=3)
        assert x.size == 0


class TestFit:
    def test_a_line_is_found_both_ways(self):
        x = np.array([0.1, 0.2, 0.3, 0.4])
        result = fit(x, 0.02 + 0.95 * x)
        assert result["ols"] == pytest.approx((0.02, 0.95))
        assert result["rma"] == pytest.approx((0.02, 0.95))
        assert (result["r"], result["n"]) == (pytest.approx(1.0), 4)

    def test_least_squares_shrinks_the_slope_where_reduced_major_axis_does_not(self):
        # x 0..3, y 0, 2, 1, 3: cov 1.0, var 1.25 each, r 0.8.
        result = fit(np.array([0.0, 1, 2, 3]), np.array([0.0, 2, 1, 3]))
        assert result["ols"] == pytest.approx((0.3, 0.8))
        assert result["rma"] == pytest.approx((0.0, 1.0))
        assert result["r"] == pytest.approx(0.8)
