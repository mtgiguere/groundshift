"""Rain-fed and irrigated runs answer different questions, so they are not mixed.

A rain-fed run scores everything the profile has. An irrigated run assumes
water arrives from elsewhere (rivers, snowmelt, groundwater): it drops the
rainfall limits, keeps temperature and frost, and says that water supply is
not assessed.
"""

import copy
import math

import pytest

from groundshift.core.envelope.caveats import profile_caveats
from groundshift.core.envelope.monthly import BIOCLIM
from groundshift.core.envelope.water import (
    RAINFALL_METHODS,
    WATER_REGIMES,
    for_water_regime,
    is_water_variable,
)

_T = {"viable_min": 10.0, "optimal_min": 15.0, "optimal_max": 25.0, "viable_max": 30.0}
_R = {"viable_min": 300.0, "optimal_min": 600.0, "optimal_max": 900.0, "viable_max": 1500.0}
_D = {"viable_min": -2.0, "optimal_min": 1.0, "optimal_max": 4.0, "viable_max": 7.0}


def _profile():
    return {
        "climate_envelope": {
            "thresholds": {
                "growing_season_temp_c": _T,
                "annual_precipitation_mm": _R,
                "dry_months": _D,
            },
            "growing_season": {
                "method": "ecocrop",
                "crop_cycle_days": {"min": 90, "max": 250},
                "mean_temp_c": _T,
                "season_rain_mm": _R,
            },
        },
        "threshold_sources": {"growing_season_temp_c": "x", "growing_season": "x"},
        "uncited": {"annual_precipitation_mm": "nobody knows", "dry_months": "nobody knows"},
    }


@pytest.mark.parametrize(
    ("variable", "water"),
    [
        ("annual_precipitation_mm", True),
        ("dry_months", True),
        ("mean_annual_temp_c", False),
        ("growing_season_temp_c", False),
        ("altitude_m", False),
    ],
)
def test_rainfall_variables_are_water_and_the_rest_are_not(variable, water):
    assert is_water_variable(variable) is water


def test_the_regimes_are_rainfed_and_irrigated():
    assert WATER_REGIMES == ("rainfed", "irrigated")


def test_a_rainfed_run_scores_the_profile_as_written():
    assert for_water_regime(_profile(), "rainfed") == _profile()


def test_an_irrigated_run_drops_the_rainfall_limits_and_keeps_temperature():
    irrigated = for_water_regime(_profile(), "irrigated")
    assert set(irrigated["climate_envelope"]["thresholds"]) == {"growing_season_temp_c"}
    season = irrigated["climate_envelope"]["growing_season"]
    assert "season_rain_mm" not in season
    assert season["mean_temp_c"] == _T


def test_an_irrigated_run_does_not_call_dropped_limits_uncited():
    assert not for_water_regime(_profile(), "irrigated").get("uncited")


def test_an_irrigated_run_says_water_supply_is_not_assessed():
    irrigated = for_water_regime(_profile(), "irrigated")
    reason = irrigated["not_scored"]["water supply"]
    assert "irrigated run" in reason
    for dropped in ("annual_precipitation_mm", "dry_months", "season rainfall"):
        assert dropped in reason
    caveats = profile_caveats(irrigated, BIOCLIM)
    assert any(c.startswith("water supply: not scored (irrigated run") for c in caveats)


def test_the_original_profile_is_not_changed():
    profile = _profile()
    before = copy.deepcopy(profile)
    for_water_regime(profile, "irrigated")
    assert profile == before


def test_a_profile_with_nothing_but_rainfall_cannot_run_irrigated():
    profile = {"climate_envelope": {"thresholds": {"annual_precipitation_mm": _R}}}
    with pytest.raises(ValueError, match="nothing left to score"):
        for_water_regime(profile, "irrigated")


def test_an_unknown_regime_is_refused():
    with pytest.raises(ValueError, match="rainfed, irrigated"):
        for_water_regime(_profile(), "sprinkled")


# --- How a rain-fed run judges water: the crop water balance, or rainfall limits

_BALANCE = {"method": "gaez", "soil_water_mm": 100.0, "depletion_fraction": 0.55, "crop_types": {}}


def _with_balance():
    profile = _profile()
    profile["climate_envelope"]["water_balance"] = _BALANCE
    profile["climate_envelope"]["growing_season"]["water"] = "spring wheat"
    profile["threshold_sources"]["water_balance"] = "GAEZ v4"
    return profile


def test_the_rainfall_methods_are_the_balance_and_annual_limits():
    assert RAINFALL_METHODS == ("balance", "annual")


def test_a_profile_with_a_water_balance_is_judged_by_it_by_default():
    rainfed = for_water_regime(_with_balance(), "rainfed")
    envelope = rainfed["climate_envelope"]
    assert envelope["water_balance"] == _BALANCE
    assert envelope["growing_season"]["water"] == "spring wheat"
    assert for_water_regime(_with_balance(), "rainfed", "balance") == rainfed


def test_the_balance_judges_too_little_rain_and_the_upper_limits_too_much():
    # The balance replaces the dry side of each rainfall total; GAEZ judges excess
    # wetness apart (fc3), which is not modelled, so Ecocrop's upper limits stay.
    envelope = for_water_regime(_with_balance(), "rainfed")["climate_envelope"]
    open_below = {**_R, "viable_min": -math.inf, "optimal_min": -math.inf}
    assert envelope["thresholds"]["annual_precipitation_mm"] == open_below
    assert envelope["growing_season"]["season_rain_mm"] == open_below


def test_the_balance_leaves_other_water_limits_whole():
    # Dry months can mean a need for a dry season (coffee's flowering), not drought.
    envelope = for_water_regime(_with_balance(), "rainfed")["climate_envelope"]
    assert envelope["thresholds"]["dry_months"] == _D
    assert envelope["thresholds"]["growing_season_temp_c"] == _T


def test_annual_keeps_the_rainfall_limits_and_drops_the_water_balance():
    annual = for_water_regime(_with_balance(), "rainfed", "annual")
    envelope = annual["climate_envelope"]
    assert "water_balance" not in envelope
    assert "water" not in envelope["growing_season"]
    assert envelope["thresholds"] == _profile()["climate_envelope"]["thresholds"]
    assert envelope["growing_season"]["season_rain_mm"] == _R


def test_without_a_water_balance_rainfall_limits_are_the_default():
    assert for_water_regime(_profile(), "rainfed", "annual") == _profile()


def test_the_balance_cannot_be_asked_of_a_profile_without_one():
    with pytest.raises(ValueError, match="no water_balance"):
        for_water_regime(_profile(), "rainfed", "balance")


def test_an_unknown_rainfall_method_is_refused():
    with pytest.raises(ValueError, match="balance, annual"):
        for_water_regime(_with_balance(), "rainfed", "monthly")


def test_an_irrigated_run_drops_the_water_balance_too():
    irrigated = for_water_regime(_with_balance(), "irrigated")
    envelope = irrigated["climate_envelope"]
    assert "water_balance" not in envelope
    assert "water" not in envelope["growing_season"]
    assert "crop water balance" in irrigated["not_scored"]["water supply"]


def test_an_irrigated_run_takes_no_rainfall_method():
    with pytest.raises(ValueError, match="rain-fed"):
        for_water_regime(_with_balance(), "irrigated", "annual")


def test_an_irrigated_run_keeps_a_winter_season_with_nothing_else_left():
    profile = {
        "climate_envelope": {
            "thresholds": {"annual_precipitation_mm": _R},
            "winter_season": {"method": "gaez_winter"},
        }
    }
    irrigated = for_water_regime(profile, "irrigated")
    assert irrigated["climate_envelope"]["winter_season"] == {"method": "gaez_winter"}


# --- Too much rain: GAEZ v4's agro-climatic constraints (fc3), with the balance

_AGC = {"method": "gaez", "input_level": "low"}


def _with_constraints():
    profile = _with_balance()
    envelope = profile["climate_envelope"]
    envelope["agro_climatic_constraints"] = dict(_AGC)
    envelope["growing_season"]["agro_climatic"] = "Spring wheat"
    profile["threshold_sources"]["agro_climatic_constraints"] = "GAEZ v4"
    return profile


def test_with_the_constraints_the_balance_and_fc3_replace_the_rainfall_totals():
    # The balance judges too little rain and fc3 too much: a total would judge both again.
    envelope = for_water_regime(_with_constraints(), "rainfed")["climate_envelope"]
    assert "annual_precipitation_mm" not in envelope["thresholds"]
    assert "season_rain_mm" not in envelope["growing_season"]
    assert envelope["agro_climatic_constraints"]["regime"] == "rainfed"
    assert envelope["growing_season"]["agro_climatic"] == "Spring wheat"


def test_the_constraints_leave_other_water_limits_whole():
    envelope = for_water_regime(_with_constraints(), "rainfed")["climate_envelope"]
    assert envelope["thresholds"]["dry_months"] == _D
    assert envelope["thresholds"]["growing_season_temp_c"] == _T


def test_replaced_rainfall_totals_are_no_longer_called_uncited():
    rainfed = for_water_regime(_with_constraints(), "rainfed")
    assert "annual_precipitation_mm" not in rainfed["uncited"]
    assert "dry_months" in rainfed["uncited"]


def test_annual_drops_the_constraints_with_the_balance():
    # Rainfall limits judge too much rain themselves; fc3 would judge it twice.
    envelope = for_water_regime(_with_constraints(), "rainfed", "annual")["climate_envelope"]
    assert "agro_climatic_constraints" not in envelope
    assert "agro_climatic" not in envelope["growing_season"]
    assert envelope["growing_season"]["season_rain_mm"] == _R
    assert envelope["thresholds"]["annual_precipitation_mm"] == _R


def test_an_irrigated_run_keeps_the_constraints_on_their_irrigated_tables():
    # A long wet season brings pests, disease and wet fields to irrigated land too.
    irrigated = for_water_regime(_with_constraints(), "irrigated")
    envelope = irrigated["climate_envelope"]
    assert envelope["agro_climatic_constraints"]["regime"] == "irrigated"
    assert envelope["growing_season"]["agro_climatic"] == "Spring wheat"
    assert "agro-climatic constraints" in irrigated["not_scored"]["water supply"]


def test_an_irrigated_run_keeps_the_reference_soil_but_judges_no_season_on_water():
    # GAEZ's growing period comes from its reference water balance, on this soil.
    envelope = for_water_regime(_with_constraints(), "irrigated")["climate_envelope"]
    assert envelope["water_balance"]["soil_water_mm"] == 100.0
    assert envelope["water_balance"]["depletion_fraction"] == 0.55
    assert "crop_types" not in envelope["water_balance"]
    assert "water" not in envelope["growing_season"]
