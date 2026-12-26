"""Landsat's sensors compared and put on one scale (core/imagery/landsat_sensors.py)."""

import numpy as np
import pytest

from groundshift.core.imagery.landsat_sensors import (
    ROY_2016,
    Harmonization,
    as_delivered,
    fit,
    fit_region,
    paired,
    roy_2016,
    scene_month,
)


class TestSceneMonth:
    def test_the_month_is_read_from_the_acquisition_date(self):
        assert scene_month("LC08_L2SP_168055_20231229_20240108_02_T1") == 12

    def test_an_id_without_a_date_is_refused_by_name(self):
        with pytest.raises(ValueError, match="'a15'"):
            scene_month("a15")


def _kept(records):
    """Kept scenes as download_landsat.py writes them, from (cell, ndvi, platform)
    or (cell, ndvi, platform, month) records, one scene per record, in January
    unless a month is given; red is 0.1 and nir makes the NDVI."""
    cells = np.array([r[0] for r in records])
    ndvi = np.array([r[1] for r in records], dtype=float)
    months = [r[3] if len(r) > 3 else 1 for r in records]
    red = np.full(ndvi.size, 0.1)
    return {
        "cells": cells,
        "red": red,
        "nir": red * (1 + ndvi) / (1 - ndvi),
        "scene": np.arange(ndvi.size),
        "scene_ids": np.array(
            [f"LX0{n % 10}_L2SP_168055_2015{m:02d}15_20200101_02_T1" for n, m in enumerate(months)]
        ),
        "platforms": np.array([r[2] for r in records]),
    }


class TestPairing:
    def test_sensors_are_compared_within_a_month_not_over_the_year(self):
        # Landsat 7 began imaging in July 1999, after the rains: over the year its
        # median read 0.11 above TM's, within a month 0.02 (Ethiopia, 1999).
        kept = _kept(
            [(0, v, "landsat-5", 1) for v in (0.2, 0.2, 0.2)]
            + [(0, v, "landsat-5", 9) for v in (0.6, 0.6, 0.6)]
            + [(0, v, "landsat-7", 9) for v in (0.62, 0.62, 0.62)]
        )
        x, y = paired(kept, "TM", "ETM+", min_scenes=3)
        np.testing.assert_allclose(x, [0.6])
        np.testing.assert_allclose(y, [0.62])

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


SENSORS = np.array(["TM", "ETM+", "OLI"])
NDVI = np.array([0.4, 0.4, 0.4])


class TestOneScale:
    def test_as_delivered_changes_nothing(self):
        np.testing.assert_array_equal(as_delivered().apply(NDVI, SENSORS), NDVI)

    def test_roy_et_al_put_etm_plus_on_olis_scale_and_take_tm_as_etm_plus(self):
        a, b = ROY_2016["ols"]
        harmonization = roy_2016({"TM", "ETM+", "OLI"})
        assert harmonization.scale == "OLI"
        np.testing.assert_allclose(harmonization.apply(NDVI, SENSORS), [a + b * 0.4] * 2 + [0.4])

    def test_without_oli_roy_et_al_have_nothing_to_change(self):
        harmonization = roy_2016({"TM", "ETM+"})
        assert harmonization.scale == "ETM+"
        np.testing.assert_array_equal(harmonization.apply(NDVI, SENSORS), NDVI)

    def test_values_carried_beyond_minus_one_to_one_are_clipped(self):
        # Ethiopia's fitted ETM+ to OLI line, 0.0346 + 1.0048 x, carries 0.97 to 1.009.
        harmonization = Harmonization(
            "OLI", "a line", {"ETM+": (0.0346, 1.0048), "TM": (-0.06, 1.0)}
        )
        out = harmonization.apply(np.array([0.97, -0.97]), np.array(["ETM+", "TM"]))
        np.testing.assert_allclose(out, [1.0, -1.0])


def _overlap_years():
    """Two kept years: TM and ETM+ in one, ETM+ and OLI in the other, each pair seen
    in the same months; ETM+ = 0.01 + 1.1 TM, OLI = 0.03 + 0.9 ETM+."""
    tm_years, oli_years = [], []
    for cell, base in enumerate((0.2, 0.3, 0.4, 0.5, 0.6)):
        for month in (2, 5):
            tm_years += [(cell, base, "landsat-5", month)]
            tm_years += [(cell, 0.01 + 1.1 * base, "landsat-7", month)]
            oli_years += [(cell, base, "landsat-7", month)]
            oli_years += [(cell, 0.03 + 0.9 * base, "landsat-8", month)]
    return [_kept(tm_years), _kept(oli_years)]


class TestFittingTheRegion:
    def test_each_sensor_is_put_on_the_newest_sensors_scale_through_the_chain(self):
        harmonization = fit_region(
            _overlap_years(), {"TM", "ETM+", "OLI"}, min_pairs=5, min_scenes=1
        )
        assert harmonization.scale == "OLI"
        assert harmonization.lines["ETM+"] == pytest.approx((0.03, 0.9))
        # TM to ETM+, then ETM+ to OLI: 0.03 + 0.9 (0.01 + 1.1 x) = 0.039 + 0.99 x.
        assert harmonization.lines["TM"] == pytest.approx((0.039, 0.99))
        np.testing.assert_allclose(
            harmonization.apply(NDVI, SENSORS), [0.039 + 0.99 * 0.4, 0.03 + 0.9 * 0.4, 0.4]
        )
        assert "ETM+ to OLI" in harmonization.method and "TM to OLI" in harmonization.method

    def test_the_lines_are_least_squares(self):
        # Scattered, so least squares and reduced major axis differ.
        olis = (0.25, 0.30, 0.48, 0.52, 0.66)
        records = []
        for cell, (etm, oli) in enumerate(zip((0.2, 0.3, 0.4, 0.5, 0.6), olis, strict=True)):
            records += [(cell, etm, "landsat-7", 3), (cell, oli, "landsat-8", 3)]
        harmonization = fit_region([_kept(records)], {"ETM+", "OLI"}, min_pairs=5, min_scenes=1)
        expected = fit(np.array([0.2, 0.3, 0.4, 0.5, 0.6]), np.array(olis))
        assert expected["ols"] != pytest.approx(expected["rma"])
        assert harmonization.lines["ETM+"] == pytest.approx(expected["ols"])

    def test_one_sensor_needs_no_fit(self):
        harmonization = fit_region([], {"TM"}, min_pairs=5)
        assert harmonization.scale == "TM" and not harmonization.lines

    def test_a_region_with_too_few_pairs_stops_and_names_the_other_choices(self):
        with pytest.raises(ValueError, match="ETM\\+ and OLI.*roy2016.*none"):
            fit_region(_overlap_years(), {"ETM+", "OLI"}, min_pairs=1000, min_scenes=1)
