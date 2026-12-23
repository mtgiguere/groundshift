"""Flag what might not be true: the caveats printed with every result.

A profile may run with thresholds nobody has published, limits it can't
score, or values that are possible but unusual; each is said in the output,
in plain words, so nobody mistakes a missing number for a checked one.
"""

import math

from groundshift.core.envelope.caveats import OBSERVED_RANGES, profile_caveats
from groundshift.core.envelope.monthly import BIOCLIM, Calculator


def _profile(thresholds: dict, **extra) -> dict:
    return {
        "crop_id": "crop",
        "climate_envelope": {"thresholds": thresholds},
        "threshold_sources": {v: "A source (2020)" for v in thresholds},
        **extra,
    }


_TEMP = {"viable_min": 10.0, "optimal_min": 18.0, "optimal_max": 21.0, "viable_max": 34.0}


def test_a_cited_profile_within_observed_climates_has_no_caveats():
    assert profile_caveats(_profile({"mean_annual_temp_c": _TEMP}), BIOCLIM) == []


def test_an_uncited_threshold_is_called_out_with_its_reason():
    profile = _profile({"mean_annual_temp_c": _TEMP})
    profile["threshold_sources"] = {}
    profile["uncited"] = {"mean_annual_temp_c": "unrevised profile"}
    assert profile_caveats(profile, BIOCLIM) == [
        "mean_annual_temp_c: no cited source for these limits (unrevised profile)"
    ]


def test_a_limit_not_scored_is_called_out_with_its_reason():
    profile = _profile({"mean_annual_temp_c": _TEMP}, not_scored={"dry season": "no source"})
    assert profile_caveats(profile, BIOCLIM) == ["dry season: not scored (no source)"]


def test_an_optimum_no_land_on_earth_has_is_flagged():
    hot = {"viable_min": 20.0, "optimal_min": 30.0, "optimal_max": 40.0, "viable_max": 45.0}
    low, high = OBSERVED_RANGES["mean_annual_temp_c"]
    (caveat,) = profile_caveats(_profile({"mean_annual_temp_c": hot}), BIOCLIM)
    assert caveat.startswith("mean_annual_temp_c: optimum 30 to 40 reaches beyond")
    assert f"{low:g} to {high:g}" in caveat


def test_viable_ends_and_open_bounds_beyond_observed_climates_are_not_flagged():
    # Viable ends can be interpolation devices (coffee's dry season reaches
    # -2 months); open bounds mean "no limit".
    wide = {"viable_min": -math.inf, "optimal_min": 18.0, "optimal_max": 21.0, "viable_max": 45.0}
    assert profile_caveats(_profile({"mean_annual_temp_c": wide}), BIOCLIM) == []


def test_a_scored_variables_method_caveat_is_included():
    calculators = {
        **BIOCLIM,
        "dry_months": Calculator(lambda c: c, "dry months", "ET0 may run high"),
    }
    dry = {"viable_min": -2.0, "optimal_min": 1.0, "optimal_max": 4.0, "viable_max": 7.0}
    caveats = profile_caveats(_profile({"dry_months": dry}), calculators)
    assert caveats == ["dry_months: ET0 may run high"]


def test_a_method_caveat_for_a_variable_the_profile_does_not_score_is_left_out():
    calculators = {
        **BIOCLIM,
        "dry_months": Calculator(lambda c: c, "dry months", "ET0 may run high"),
    }
    assert profile_caveats(_profile({"mean_annual_temp_c": _TEMP}), calculators) == []


def test_the_runs_et0_caveat_is_said_once_when_the_profile_reads_et0():
    from groundshift.core.envelope.calculators import load_calculators
    from groundshift.core.envelope.et0 import Et0Setting

    calculators = load_calculators()
    hargreaves = Et0Setting("hargreaves", None)
    months = {"viable_min": 0.0, "optimal_min": 0.0, "optimal_max": 3.0, "viable_max": 6.0}
    dry = _profile({"dry_months": months})
    caveats = profile_caveats(dry, calculators, hargreaves)
    assert caveats.count(f"ET0: {hargreaves.caveat()}") == 1
    assert not any(c.startswith("dry_months:") for c in caveats)


def test_no_et0_caveat_for_a_profile_that_does_not_read_et0():
    from groundshift.core.envelope.et0 import Et0Setting

    profile = _profile({"mean_annual_temp_c": _TEMP})
    assert profile_caveats(profile, BIOCLIM, Et0Setting("hargreaves", None)) == []


def test_uncited_thresholds_with_the_same_reason_share_one_line():
    # Three identical lines read as noise; one line keeps it readable.
    profile = _profile({"mean_annual_temp_c": _TEMP, "altitude_m": _TEMP})
    profile["threshold_sources"] = {}
    profile["uncited"] = {"mean_annual_temp_c": "unrevised", "altitude_m": "unrevised"}
    assert profile_caveats(profile, BIOCLIM) == [
        "mean_annual_temp_c, altitude_m: no cited source for these limits (unrevised)"
    ]


def test_a_growing_season_with_a_killing_temperature_carries_its_caveat():
    profile = {
        "climate_envelope": {
            "thresholds": {},
            "growing_season": {
                "method": "ecocrop",
                "crop_cycle_days": {"min": 90, "max": 250},
                "mean_temp_c": {
                    "viable_min": 5,
                    "optimal_min": 15,
                    "optimal_max": 23,
                    "viable_max": 27,
                },
                "season_rain_mm": {
                    "viable_min": 300,
                    "optimal_min": 750,
                    "optimal_max": 900,
                    "viable_max": 1600,
                },
                "killing_temp_c": -20,
            },
        },
        "threshold_sources": {"growing_season": "Ecocrop"},
    }
    (caveat,) = profile_caveats(profile, BIOCLIM)
    assert caveat.startswith("growing season: killing cold is checked against the monthly mean")


def test_an_uncited_growing_season_says_so():
    profile = {"climate_envelope": {"thresholds": {}}, "uncited": {"growing_season": "unknown"}}
    assert profile_caveats(profile, BIOCLIM) == [
        "growing_season: no cited source for these limits (unknown)"
    ]


def test_a_winter_season_carries_its_caveat():
    from groundshift.core.envelope.winter import WinterSeason

    block = {
        "method": "gaez_winter",
        "dormancy_below_c": 5.0,
        "dormancy_max_days": 200,
        "cold_kill_c": {"oceanic": -8.0, "continental": -11.0},
        "vernalization": {
            "tvn": -1.0,
            "tvopt": 5.0,
            "tvx": 15.0,
            "vd0": 10.0,
            "vd100": 45.0,
            "after_days": 60,
        },
        "cycles": [{"pre_days": 40, "post_days": 120, "heat_units": [1400, 1500, 2200, 2500]}],
    }
    profile = {
        "climate_envelope": {"winter_season": block, "thresholds": {}},
        "threshold_sources": {"winter_season": "GAEZ v4"},
    }
    expected = "winter season: " + WinterSeason.from_profile(block).calculator().caveat
    assert expected in profile_caveats(profile, BIOCLIM)


def test_a_gaez_season_carries_its_caveat():
    from groundshift.core.envelope.gaez_profile import ProfileSeason

    block = {
        "method": "gaez_profile",
        "name": "sub-tropical wheat",
        "cycles": [{"days": 105, "heat_units": [1400, 1500, 2050, 2300]}],
        "constraints": [{"days_in": ["L1a", "L1b"], "at_most": [0, 0, 0]}],
    }
    profile = {
        "climate_envelope": {"gaez_seasons": [block], "thresholds": {}},
        "threshold_sources": {"gaez_seasons": "GAEZ v4"},
    }
    expected = "sub-tropical wheat: " + ProfileSeason.from_profile(block).calculator().caveat
    assert expected in profile_caveats(profile, BIOCLIM)


def test_seasons_with_the_same_caveat_share_one_line():
    from groundshift.core.envelope.gaez_profile import ProfileSeason

    block = {
        "method": "gaez_profile",
        "cycles": [{"days": 105, "heat_units": [1400, 1500, 2050, 2300]}],
        "constraints": [{"days_in": ["L1a", "L1b"], "at_most": [0, 0, 0]}],
    }
    names = ["lowland maize", "highland maize, 120-150 days"]
    profile = {
        "climate_envelope": {
            "gaez_seasons": [{**block, "name": n} for n in names],
            "thresholds": {},
        },
        "threshold_sources": {"gaez_seasons": "GAEZ v4"},
    }
    caveat = ProfileSeason.from_profile({**block, "name": names[0]}).calculator().caveat
    caveats = profile_caveats(profile, BIOCLIM)
    assert f"lowland maize / highland maize, 120-150 days: {caveat}" in caveats
    assert not any(c.startswith("lowland maize: ") for c in caveats)
