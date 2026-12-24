"""
Tests for score_anchors.

Synthetic DataArrays use x (lon, ascending) and y (lat, descending) to
match the convention rioxarray produces when opening GeoTIFFs.
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.calibration.anchor_scorer import score_anchors
from groundshift.models.anchor_score import AnchorScore
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.calibration_anchor import CalibrationAnchor
from groundshift.models.suitability_result import SuitabilityResult

# 5×5 grid: lon 30–50 (step 5), lat 20→0 (step -5, descending like a raster)
_LONS = np.array([30.0, 35.0, 40.0, 45.0, 50.0])
_LATS = np.array([20.0, 15.0, 10.0, 5.0, 0.0])


def _make_result(score_fill: float = 0.8, conf_fill: float = 0.9) -> SuitabilityResult:
    data = np.full((5, 5), score_fill)
    conf = np.full((5, 5), conf_fill)
    score_da = xr.DataArray(data, dims=["y", "x"], coords={"y": _LATS, "x": _LONS})
    conf_da = xr.DataArray(conf, dims=["y", "x"], coords={"y": _LATS, "x": _LONS})
    return SuitabilityResult(score=score_da, confidence=conf_da)


def _anchor(
    role: str, min_lon: float, min_lat: float, max_lon: float, max_lat: float
) -> CalibrationAnchor:
    return CalibrationAnchor(
        anchor_id="test",
        name="Test",
        role=role,
        region=BoundingBox(min_lon=min_lon, min_lat=min_lat, max_lon=max_lon, max_lat=max_lat),
    )


def test_score_anchors_returns_one_result_per_anchor():
    anchors = [
        _anchor("origin_center", 33.0, 3.0, 42.0, 12.0),
        _anchor("production_reference", 33.0, 3.0, 42.0, 12.0),
    ]
    results = score_anchors(_make_result(), anchors)
    assert len(results) == 2


def test_score_anchors_returns_anchor_score_instances():
    anchors = [_anchor("origin_center", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(), anchors)
    assert isinstance(results[0], AnchorScore)


def test_score_anchors_returns_empty_list_for_no_anchors():
    assert score_anchors(_make_result(), []) == []


def test_score_anchors_mean_score_reflects_clipped_region():
    # Only the cell at (x=35, y=5) is in the anchor bbox.
    # Set that cell to 0.5; everything else to 0.9.
    data = np.full((5, 5), 0.9)
    # y=5 is index 3, x=35 is index 1
    data[3, 1] = 0.5
    score_da = xr.DataArray(data, dims=["y", "x"], coords={"y": _LATS, "x": _LONS})
    conf_da = xr.DataArray(np.ones((5, 5)), dims=["y", "x"], coords={"y": _LATS, "x": _LONS})
    result = SuitabilityResult(score=score_da, confidence=conf_da)

    anchor = _anchor("origin_center", 34.0, 4.0, 36.0, 6.0)  # clips to x=35, y=5 only
    scores = score_anchors(result, [anchor])
    assert scores[0].score == pytest.approx(0.5)


def test_score_anchors_origin_center_expected_min_is_0_70():
    anchors = [_anchor("origin_center", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(), anchors)
    assert results[0].expected_min == pytest.approx(0.70)


def test_score_anchors_production_reference_expected_min_is_0_60():
    anchors = [_anchor("production_reference", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(), anchors)
    assert results[0].expected_min == pytest.approx(0.60)


def test_score_anchors_stress_reference_expected_min_is_none():
    anchors = [_anchor("stress_reference", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(), anchors)
    assert results[0].expected_min is None


def test_score_anchors_origin_center_alert_triggers_below_threshold():
    # score_fill=0.5 < expected_min 0.70 → alert
    anchors = [_anchor("origin_center", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(score_fill=0.5), anchors)
    assert results[0].alert_triggered is True


def test_score_anchors_origin_center_no_alert_above_threshold():
    # score_fill=0.8 > expected_min 0.70 → no alert
    anchors = [_anchor("origin_center", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(score_fill=0.8), anchors)
    assert results[0].alert_triggered is False


def test_score_anchors_production_reference_alert_triggers_below_threshold():
    # score_fill=0.5 < expected_min 0.60 → alert
    anchors = [_anchor("production_reference", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(score_fill=0.5), anchors)
    assert results[0].alert_triggered is True


def test_score_anchors_stress_reference_never_triggers_alert():
    # stress_reference has no expected_min — never alerts regardless of score
    anchors = [_anchor("stress_reference", 33.0, 3.0, 42.0, 12.0)]
    results = score_anchors(_make_result(score_fill=0.95), anchors)
    assert results[0].alert_triggered is False


def test_score_anchors_no_alert_when_anchor_outside_result_extent():
    # Anchor bbox falls entirely outside the DataArray extent → mean is NaN.
    # NaN score must not trigger an alert (it's a data gap, not a bad score).
    anchor = _anchor("origin_center", 100.0, 80.0, 110.0, 85.0)
    results = score_anchors(_make_result(), [anchor])
    assert results[0].alert_triggered is False


# --- water regime: an anchor is checked only in runs of its own regime


def _irrigated(role="production_reference"):
    anchor = _anchor(role, 33.0, 3.0, 42.0, 12.0)
    anchor.water = "irrigated"
    return anchor


def test_an_irrigated_anchor_is_not_judged_by_a_rainfed_run():
    (score,) = score_anchors(_make_result(score_fill=0.0), [_irrigated()])
    assert not score.alert_triggered
    assert score.expected_min is None
    assert score.not_checked == "irrigated anchor: checked with --water irrigated"


def test_an_irrigated_anchor_is_judged_by_an_irrigated_run():
    (score,) = score_anchors(_make_result(score_fill=0.0), [_irrigated()], water_regime="irrigated")
    assert score.alert_triggered
    assert score.not_checked == ""


def test_a_rainfed_anchor_is_not_judged_by_an_irrigated_run():
    anchor = _anchor("origin_center", 33.0, 3.0, 42.0, 12.0)
    (score,) = score_anchors(_make_result(score_fill=0.0), [anchor], water_regime="irrigated")
    assert not score.alert_triggered
    assert score.not_checked == "rain-fed anchor: checked in rain-fed runs"


def test_anchors_are_rainfed_unless_they_say_otherwise():
    assert _anchor("origin_center", 33.0, 3.0, 42.0, 12.0).water == "rainfed"


def test_an_unknown_anchor_water_regime_is_refused():
    with pytest.raises(ValueError, match="water"):
        CalibrationAnchor(
            anchor_id="t",
            name="T",
            role="origin_center",
            region=BoundingBox(min_lon=0, min_lat=0, max_lon=1, max_lat=1),
            water="flooded",
        )


# ---------------------------------------------------------------------------
# Judged where the crop is grown
# ---------------------------------------------------------------------------


def _scores(values) -> SuitabilityResult:
    da = xr.DataArray(np.asarray(values, float), dims=["y", "x"], coords={"y": _LATS, "x": _LONS})
    return SuitabilityResult(score=da, confidence=xr.full_like(da, 0.9))


def _crop_area(hectares, quality=1.0, crop="grape"):
    from groundshift.core.calibration.crop_area import CropArea

    ha = xr.DataArray(np.asarray(hectares, float), dims=["y", "x"], coords={"y": _LATS, "x": _LONS})
    q = xr.full_like(ha, quality).where(ha > 0)
    return CropArea(crop=crop, hectares=ha, quality=q, source="test crop map")


# Scores rise west to east; the whole box (all 25 cells) averages 0.5.
_GRADIENT = np.tile([0.1, 0.3, 0.5, 0.7, 0.9], (5, 1))
_BOX = (30.0, 0.0, 50.0, 20.0)


class TestJudgedWhereTheCropIsGrown:
    def test_the_score_is_weighted_by_harvested_area(self):
        hectares = np.zeros((5, 5))
        hectares[2, 3], hectares[2, 4] = 100.0, 300.0  # scores 0.7 and 0.9
        result = score_anchors(
            _scores(_GRADIENT),
            [_anchor("production_reference", *_BOX)],
            crop_area=_crop_area(hectares),
        )[0]
        assert result.score == pytest.approx((0.7 * 100 + 0.9 * 300) / 400)
        assert not result.alert_triggered  # the whole box (0.5) would alert

    def test_the_basis_names_the_area_crop_and_census_level(self):
        hectares = np.zeros((5, 5))
        hectares[2, 4] = 2500.0
        result = score_anchors(
            _scores(_GRADIENT),
            [_anchor("production_reference", *_BOX)],
            crop_area=_crop_area(hectares, quality=0.75),
        )[0]
        assert result.basis == (
            "weighted by 2.5 thousand ha of grape (census mostly state or province)"
        )

    def test_national_statistics_alone_cannot_place_the_crop_so_the_whole_box_is_judged(self):
        hectares = np.zeros((5, 5))
        hectares[2, 4] = 2500.0
        result = score_anchors(
            _scores(_GRADIENT),
            [_anchor("production_reference", *_BOX)],
            crop_area=_crop_area(hectares, quality=0.25),
        )[0]
        assert result.score == pytest.approx(0.5)
        assert result.basis == (
            "whole box: the crop map has only national statistics for grape here, "
            "so it cannot place the crop within the box"
        )

    def test_a_box_where_the_map_records_no_crop_is_judged_whole(self):
        result = score_anchors(
            _scores(_GRADIENT),
            [_anchor("production_reference", *_BOX)],
            crop_area=_crop_area(np.zeros((5, 5))),
        )[0]
        assert result.score == pytest.approx(0.5)
        assert result.basis == "whole box: the crop map records no grape here"

    def test_area_in_unscored_cells_does_not_count(self):
        values = _GRADIENT.copy()
        values[2, 4] = np.nan
        hectares = np.zeros((5, 5))
        hectares[2, 3], hectares[2, 4] = 100.0, 9999.0
        result = score_anchors(
            _scores(values),
            [_anchor("production_reference", *_BOX)],
            crop_area=_crop_area(hectares),
        )[0]
        assert result.score == pytest.approx(0.7)
        assert "0.1 thousand ha" in result.basis

    def test_without_a_crop_map_the_whole_box_is_judged_as_before(self):
        result = score_anchors(_scores(_GRADIENT), [_anchor("production_reference", *_BOX)])[0]
        assert result.score == pytest.approx(0.5)
        assert result.basis == ""


# ---------------------------------------------------------------------------
# Judged within a published elevation band
# ---------------------------------------------------------------------------

# Elevation rises south to north: 500, 1000, 1500, 2000, 2500 m by row, so a
# 991-2263 m band keeps the three middle rows (lat 15, 10, 5).
_ELEVATION = xr.DataArray(
    np.repeat([[2500.0], [2000.0], [1500.0], [1000.0], [500.0]], 5, axis=1),
    dims=["y", "x"],
    coords={"y": _LATS, "x": _LONS},
)
# Scores rise north to south: 0.1 (lat 20) ... 0.9 (lat 0).
_NORTH_SOUTH = np.tile([[0.1], [0.3], [0.5], [0.7], [0.9]], (1, 5))


def _banded(role="origin_center", band=(991.0, 2263.0)):
    return CalibrationAnchor(
        anchor_id="sidama",
        name="Sidama",
        role=role,
        region=BoundingBox(min_lon=30.0, min_lat=0.0, max_lon=50.0, max_lat=20.0),
        elevation_m=band,
        elevation_source="a field survey",
    )


class TestJudgedWithinAnElevationBand:
    def test_only_cells_within_the_band_are_judged(self):
        result = score_anchors(_scores(_NORTH_SOUTH), [_banded()], elevation=_ELEVATION)[0]
        assert result.score == pytest.approx((0.3 + 0.5 + 0.7) / 3)

    def test_the_band_is_inclusive_at_both_ends(self):
        band = (1000.0, 2000.0)
        result = score_anchors(_scores(_NORTH_SOUTH), [_banded(band=band)], elevation=_ELEVATION)[0]
        assert result.score == pytest.approx((0.3 + 0.5 + 0.7) / 3)

    def test_the_basis_says_which_elevations_were_judged(self):
        result = score_anchors(_scores(_NORTH_SOUTH), [_banded()], elevation=_ELEVATION)[0]
        assert result.basis == "cells at 991-2263 m only (15 cells)"

    def test_the_band_and_the_crop_map_combine(self):
        # Area at 2500 m (row 0) lies outside the band and does not count.
        hectares = np.zeros((5, 5))
        hectares[0, 0], hectares[2, 0], hectares[3, 0] = 5000.0, 100.0, 300.0
        result = score_anchors(
            _scores(_NORTH_SOUTH),
            [_banded()],
            crop_area=_crop_area(hectares, crop="coffee"),
            elevation=_ELEVATION,
        )[0]
        assert result.score == pytest.approx((0.5 * 100 + 0.7 * 300) / 400)
        assert result.basis.startswith("cells at 991-2263 m only (15 cells); weighted by 0.4")

    def test_with_only_national_statistics_the_band_is_judged_whole(self):
        hectares = np.zeros((5, 5))
        hectares[2, 0] = 100.0
        result = score_anchors(
            _scores(_NORTH_SOUTH),
            [_banded()],
            crop_area=_crop_area(hectares, quality=0.25, crop="coffee"),
            elevation=_ELEVATION,
        )[0]
        assert result.score == pytest.approx((0.3 + 0.5 + 0.7) / 3)
        assert result.basis.startswith("cells at 991-2263 m only (15 cells); whole band: ")

    def test_cells_of_unknown_elevation_are_left_out(self):
        elevation = _ELEVATION.copy()
        elevation[1, :] = np.nan  # the 2000 m row (score 0.3)
        result = score_anchors(_scores(_NORTH_SOUTH), [_banded()], elevation=elevation)[0]
        assert result.score == pytest.approx((0.5 + 0.7) / 2)

    def test_a_band_with_no_cells_scores_nothing_and_does_not_alert(self):
        result = score_anchors(
            _scores(_NORTH_SOUTH), [_banded(band=(3000.0, 4000.0))], elevation=_ELEVATION
        )[0]
        assert np.isnan(result.score)
        assert not result.alert_triggered
        assert result.basis == "no cells at 3000-4000 m in the box"

    def test_a_banded_anchor_without_elevation_is_refused(self):
        with pytest.raises(ValueError, match="'sidama'.*elevation"):
            score_anchors(_scores(_NORTH_SOUTH), [_banded()])

    def test_elevation_on_another_grid_is_refused(self):
        shifted = _ELEVATION.assign_coords(x=_LONS + 0.5)
        with pytest.raises(ValueError, match="same grid"):
            score_anchors(_scores(_NORTH_SOUTH), [_banded()], elevation=shifted)

    def test_anchors_without_a_band_ignore_elevation(self):
        result = score_anchors(
            _scores(_NORTH_SOUTH), [_anchor("origin_center", *_BOX)], elevation=_ELEVATION
        )[0]
        assert result.score == pytest.approx(0.5)
        assert result.basis == ""

    def test_a_banded_anchor_outside_the_run_says_nothing_about_its_band(self):
        # Sidama in a Colombia run: outside the region, as any anchor would be.
        far = CalibrationAnchor(
            anchor_id="sidama",
            name="Sidama",
            role="origin_center",
            region=BoundingBox(min_lon=100.0, min_lat=40.0, max_lon=110.0, max_lat=50.0),
            elevation_m=(991.0, 2263.0),
            elevation_source="a field survey",
        )
        result = score_anchors(_scores(_NORTH_SOUTH), [far], elevation=_ELEVATION)[0]
        assert np.isnan(result.score)
        assert result.basis == ""
        assert not result.alert_triggered

    def test_the_count_is_of_scored_cells_within_the_band(self):
        values = _NORTH_SOUTH.copy()
        values[2, 2] = np.nan  # a 1500 m cell with no score (sea, say)
        result = score_anchors(_scores(values), [_banded()], elevation=_ELEVATION)[0]
        assert result.basis == "cells at 991-2263 m only (14 cells)"


# ---------------------------------------------------------------------------
# Any grid orientation
# ---------------------------------------------------------------------------


def _south_up(layer: xr.DataArray) -> xr.DataArray:
    """The same cells, stored with latitude ascending (as some NetCDFs are)."""
    return layer.sortby("y")


class TestAnyOrientation:
    # The box was selected by slicing latitude north to south, which on a grid with
    # latitude ascending selected nothing and scored the anchor NaN.
    def test_an_anchor_scores_the_same_on_a_south_up_grid(self):
        anchor = _anchor("production_reference", 33.0, 3.0, 42.0, 12.0)
        north_up = score_anchors(_scores(_NORTH_SOUTH), [anchor])[0]
        result = _scores(_NORTH_SOUTH)
        flipped = SuitabilityResult(
            score=_south_up(result.score), confidence=_south_up(result.confidence)
        )
        south_up = score_anchors(flipped, [anchor])[0]
        assert north_up.score == pytest.approx((0.5 + 0.7) / 2)  # rows at 10° and 5°
        assert south_up.score == pytest.approx(north_up.score)

    def test_the_band_and_the_crop_map_work_on_a_south_up_grid(self):
        hectares = np.zeros((5, 5))
        hectares[1, 0], hectares[3, 0] = 100.0, 300.0  # rows at 2000 m and 1000 m: 0.3 and 0.7
        area = _crop_area(hectares)
        result = _scores(_NORTH_SOUTH)
        flipped = SuitabilityResult(
            score=_south_up(result.score), confidence=_south_up(result.confidence)
        )
        flipped_area = type(area)(
            crop=area.crop,
            hectares=_south_up(area.hectares),
            quality=_south_up(area.quality),
            source=area.source,
        )
        north_up = score_anchors(result, [_banded()], crop_area=area, elevation=_ELEVATION)[0]
        south_up = score_anchors(
            flipped, [_banded()], crop_area=flipped_area, elevation=_south_up(_ELEVATION)
        )[0]
        assert north_up.score == pytest.approx((0.3 * 100 + 0.7 * 300) / 400)
        assert (south_up.score, south_up.basis) == (pytest.approx(north_up.score), north_up.basis)
