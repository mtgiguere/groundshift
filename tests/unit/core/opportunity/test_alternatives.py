"""Alternative crops ranked by their projected suitability where a crop is losing."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.core.opportunity.alternatives import (
    Candidate,
    rank_alternatives,
    scoring_method,
)
from groundshift.models.loss_zone import LossZone, LossZoneResult
from groundshift.models.predict_result import PredictProjection, PredictResult
from groundshift.models.suitability_result import SuitabilityResult

_PROFILES = Path(__file__).parents[4] / "crop_profiles"
_X = [30.0, 31.0, 32.0]


def _cells(values, x=_X) -> xr.DataArray:
    return xr.DataArray(
        [np.asarray(values, dtype=float)], dims=("y", "x"), coords={"y": [8.0], "x": x}
    )


def _zones(*masks, projections=(("ssp245", 2040), ("ssp585", 2100))) -> LossZoneResult:
    return LossZoneResult(
        zones=[
            LossZone(scenario=s, horizon_year=h, mask=_cells(m).astype(bool), confidence="low")
            for (s, h), m in zip(projections, masks, strict=False)
        ]
    )


def _predict(*scores, projections=(("ssp245", 2040), ("ssp585", 2100)), x=_X) -> PredictResult:
    return PredictResult(
        projections=[
            PredictProjection(
                scenario=s,
                horizon_year=h,
                suitability=SuitabilityResult(score=_cells(v, x), confidence=_cells(v, x)),
            )
            for (s, h), v in zip(projections, scores, strict=False)
        ]
    )


def _candidate(crop_id, *scores, method="climate limits", **kwargs) -> Candidate:
    return Candidate(crop_id, crop_id.title(), method, _predict(*scores, **kwargs))


class TestRanking:
    def test_a_crop_is_judged_on_the_loss_zone_alone(self):
        # Cell 0 is the zone. Tea suits it; olive suits only the cells outside it.
        loss = _zones([1, 0, 0], projections=[("ssp245", 2040)])
        tea = _candidate("tea", [0.9, 0.1, 0.1], projections=[("ssp245", 2040)])
        olive = _candidate("olive", [0.5, 1.0, 1.0], projections=[("ssp245", 2040)])
        result = rank_alternatives(loss, [olive, tea])
        assert [c.crop_id for c in result.ranked] == ["tea", "olive"]
        assert result.ranked[0].means == (pytest.approx(0.9),)
        assert result.ranked[1].means == (pytest.approx(0.5),)

    def test_each_zone_is_a_column_and_the_rank_is_their_average(self):
        loss = _zones([1, 1, 0], [0, 0, 1])
        maize = _candidate("maize", [0.2, 0.4, 0.0], [0.0, 0.0, 0.9])  # 0.3 and 0.9
        tea = _candidate("tea", [0.6, 0.6, 0.0], [0.0, 0.0, 0.5])  # 0.6 and 0.5
        result = rank_alternatives(loss, [tea, maize])
        assert result.columns == (("ssp245", 2040), ("ssp585", 2100))
        assert result.zone_cells == (2, 1)
        assert [c.crop_id for c in result.ranked] == ["maize", "tea"]
        assert result.ranked[0].means == (pytest.approx(0.3), pytest.approx(0.9))
        assert result.ranked[0].score == pytest.approx(0.6)
        assert result.ranked[1].score == pytest.approx(0.55)

    def test_a_projection_without_a_loss_zone_is_said_and_left_out_of_the_rank(self):
        loss = _zones([0, 0, 0], [1, 0, 0])
        tea = _candidate("tea", [0.9, 0.9, 0.9], [0.4, 0.0, 0.0])
        result = rank_alternatives(loss, [tea])
        assert result.zone_cells == (0, 1)
        assert result.ranked[0].means == (None, pytest.approx(0.4))
        assert result.ranked[0].score == pytest.approx(0.4)

    def test_cells_a_crop_has_no_score_for_are_left_out_and_flagged(self):
        loss = _zones([1, 1, 0], [1, 0, 0])
        cacao = _candidate("cacao", [0.8, np.nan, 0.0], [np.nan, 0.0, 0.0])
        crop = rank_alternatives(loss, [cacao]).ranked[0]
        assert crop.means[0] == pytest.approx(0.8)
        assert np.isnan(crop.means[1])
        assert crop.partial == (True, True)
        assert crop.score == pytest.approx(0.8)

    def test_a_fully_scored_zone_is_not_flagged(self):
        loss = _zones([1, 1, 0], projections=[("ssp245", 2040)])
        tea = _candidate("tea", [0.5, 0.7, np.nan], projections=[("ssp245", 2040)])
        assert rank_alternatives(loss, [tea]).ranked[0].partial == (False,)

    def test_a_crop_with_no_score_in_any_zone_ranks_last(self):
        loss = _zones([1, 0, 0], projections=[("ssp245", 2040)])
        none = _candidate("wheat", [np.nan, 1.0, 1.0], projections=[("ssp245", 2040)])
        low = _candidate("olive", [0.01, 0.0, 0.0], projections=[("ssp245", 2040)])
        result = rank_alternatives(loss, [none, low])
        assert [c.crop_id for c in result.ranked] == ["olive", "wheat"]
        assert np.isnan(result.ranked[1].score)

    def test_ties_keep_the_candidates_order(self):
        loss = _zones([1, 0, 0], projections=[("ssp245", 2040)])
        crops = [
            _candidate(c, [0.5, 0.0, 0.0], projections=[("ssp245", 2040)])
            for c in ("wheat", "cacao", "tea")
        ]
        assert [c.crop_id for c in rank_alternatives(loss, crops).ranked] == [
            "wheat",
            "cacao",
            "tea",
        ]

    def test_the_crop_itself_is_given_on_the_same_zones_for_reference(self):
        loss = _zones([1, 1, 0], [0, 0, 1])
        own = _candidate("coffee", [0.1, 0.3, 0.9], [0.9, 0.9, 0.05])
        result = rank_alternatives(loss, [], current=own)
        assert result.current.crop_name == "Coffee"
        assert result.current.means == (pytest.approx(0.2), pytest.approx(0.05))
        assert result.ranked == []

    def test_without_the_crop_itself_there_is_no_reference(self):
        assert rank_alternatives(_zones([1, 0, 0]), []).current is None


class TestRefusals:
    def test_a_score_on_another_grid_is_refused(self):
        loss = _zones([1, 0, 0], projections=[("ssp245", 2040)])
        moved = _candidate(
            "tea", [0.5, 0.5, 0.5], projections=[("ssp245", 2040)], x=[30.5, 31.5, 32.5]
        )
        with pytest.raises(ValueError, match="same grid"):
            rank_alternatives(loss, [moved])

    def test_a_projection_without_a_loss_zone_needs_no_score(self):
        # Prescribe scores other crops only where there is a zone to rank them in.
        loss = _zones([0, 0, 0], [1, 0, 0])
        tea = _candidate("tea", [0.4, 0.0, 0.0], projections=[("ssp585", 2100)])
        assert rank_alternatives(loss, [tea]).ranked[0].means == (None, pytest.approx(0.4))

    def test_a_crop_missing_a_zones_projection_is_refused(self):
        loss = _zones([1, 0, 0], [1, 0, 0])
        short = _candidate("tea", [0.5, 0.5, 0.5], projections=[("ssp245", 2040)])
        with pytest.raises(ValueError, match=r"tea.*ssp585.*2100"):
            rank_alternatives(loss, [short])


class TestScoringMethod:
    def test_a_crop_scored_on_its_limits_alone(self):
        assert scoring_method({"climate_envelope": {"thresholds": {}}}) == "climate limits"

    def test_gaez_crop_cycles_and_perennials_and_ecocrop_seasons_are_named(self):
        def envelope(**blocks):
            return {"climate_envelope": {"thresholds": {}, **blocks}}

        assert scoring_method(envelope(gaez_seasons=[{"method": "gaez_profile"}])) == (
            "GAEZ v4 crop cycles"
        )
        assert scoring_method(envelope(winter_season={"method": "gaez_winter"})) == (
            "GAEZ v4 crop cycles"
        )
        assert scoring_method(envelope(gaez_seasons=[{"method": "gaez_perennial"}])) == (
            "GAEZ v4 perennial"
        )
        assert scoring_method(envelope(growing_season={"method": "ecocrop"})) == (
            "Ecocrop growing season"
        )

    @pytest.mark.parametrize(
        ("crop", "method"),
        [
            ("coffee", "GAEZ v4 perennial"),
            ("tea", "climate limits"),
            ("olive", "climate limits"),
            ("wine_grape", "climate limits"),
            ("maize", "GAEZ v4 crop cycles"),
            ("wheat", "GAEZ v4 crop cycles"),
            ("cacao", "GAEZ v4 perennial"),
        ],
    )
    def test_each_shipped_crop_is_named_by_how_it_is_scored(self, crop, method):
        assert scoring_method(load_profile_from_yaml(_PROFILES / f"{crop}.yaml")) == method
