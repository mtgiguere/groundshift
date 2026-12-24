from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.et0 import hargreaves_monthly
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)
TIME_RANGE = TimeRange(start=datetime(2020, 1, 1), end=datetime(2021, 1, 1))

_PROFILE = {
    "crop_id": "coffee_arabica",
    "climate_envelope": {
        "thresholds": {
            "mean_annual_temp_c": {
                "viable_min": 15.0,
                "optimal_min": 18.0,
                "optimal_max": 24.0,
                "viable_max": 30.0,
            },
            "annual_precipitation_mm": {
                "viable_min": 1200.0,
                "optimal_min": 1500.0,
                "optimal_max": 2500.0,
                "viable_max": 3000.0,
            },
        }
    },
}


class _ConstantSource(ClimateDataSource):
    """Returns a uniform grid of a fixed value for each named variable."""

    def __init__(self, values: dict[str, float]) -> None:
        self._values = values

    def provenance(self) -> str:
        return "synthetic test climate"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        return xr.DataArray(np.full((4, 4), self._values[variable]))


def test_compute_envelope_returns_dataarray():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert isinstance(result, xr.DataArray)


def test_compute_envelope_optimal_climate_scores_one():
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1.0)


def test_compute_envelope_impossible_temp_scores_zero():
    source = _ConstantSource({"mean_annual_temp_c": 5.0, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.0)


def test_compute_envelope_applies_liebig_min():
    # Temp optimal, precip below viable → envelope = 0.0
    source = _ConstantSource({"mean_annual_temp_c": 21.0, "annual_precipitation_mm": 100.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.0)


def test_compute_envelope_partial_score_reflects_worst_variable():
    # Temp on lower ramp (score=0.5), precip optimal (score=1.0) → min=0.5
    source = _ConstantSource({"mean_annual_temp_c": 16.5, "annual_precipitation_mm": 2000.0})
    result = compute_envelope(_PROFILE, source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.5)


def test_compute_envelope_raises_on_unknown_source_variable():
    source = _ConstantSource({"mean_annual_temp_c": 21.0})  # missing precipitation
    with pytest.raises(KeyError):
        compute_envelope(_PROFILE, source, REGION, TIME_RANGE)


# --- growing_season: Ecocrop planting window scored with the thresholds


class _MonthlySource(_ConstantSource):
    """Constant named variables plus constant months for crop calculators."""

    def __init__(self, values, tavg, prec):
        super().__init__(values)
        self._tavg, self._prec = tavg, prec

    def compute(self, calculator, region, time_range):
        from groundshift.core.envelope.monthly import MonthlyClimate

        def grid(v):
            return xr.DataArray(np.full((12, 4, 4), float(v)), dims=("month", "y", "x"))

        climate = MonthlyClimate(
            tmin=grid(self._tavg - 5), tmax=grid(self._tavg + 5), prec=grid(self._prec)
        )
        climate = climate.with_et0(hargreaves_monthly(climate))
        return calculator.compute(climate).drop_vars(["month"], errors="ignore")

    def fetch(self, variable, region, time_range):
        return xr.DataArray(np.full((4, 4), self._values[variable]), dims=("y", "x"))


_SEASON = {
    "method": "ecocrop",
    "crop_cycle_days": {"min": 90, "max": 250},
    "mean_temp_c": {"viable_min": 5, "optimal_min": 15, "optimal_max": 23, "viable_max": 27},
    "season_rain_mm": {
        "viable_min": 300,
        "optimal_min": 750,
        "optimal_max": 900,
        "viable_max": 1600,
    },
}
_ALTITUDE = {"viable_min": 0.0, "optimal_min": 0.0, "optimal_max": 2000.0, "viable_max": 4000.0}


def _season_profile(thresholds):
    return {"climate_envelope": {"growing_season": _SEASON, "thresholds": thresholds}}


def test_a_growing_season_alone_is_scored():
    source = _MonthlySource({}, tavg=10.0, prec=150.0)
    result = compute_envelope(_season_profile({}), source, REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(0.5)


def test_a_growing_season_is_scored_with_the_other_thresholds_by_minimum():
    source = _MonthlySource({"altitude_m": 3000.0}, tavg=18.0, prec=150.0)
    profile = _season_profile({"altitude_m": _ALTITUDE})
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == pytest.approx(0.5)
    source = _MonthlySource({"altitude_m": 1000.0}, tavg=10.0, prec=150.0)
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == pytest.approx(0.5)


# --- winter_season: the better of the growing season and the winter season


class _SeasonalSource(_MonthlySource):
    """Months that follow a given annual cycle, so a winter can exist."""

    def __init__(self, values, tavg_by_month, prec):
        super().__init__(values, tavg=0.0, prec=prec)
        self._cycle = np.asarray(tavg_by_month, dtype=float)

    def compute(self, calculator, region, time_range):
        from groundshift.core.envelope.monthly import MonthlyClimate

        def grid(v):
            return xr.DataArray(
                np.broadcast_to(np.asarray(v, float).reshape(-1, 1, 1), (12, 4, 4)).copy(),
                dims=("month", "y", "x"),
            )

        climate = MonthlyClimate(
            tmin=grid(self._cycle - 5),
            tmax=grid(self._cycle + 5),
            prec=grid(np.full(12, self._prec)),
        )
        climate = climate.with_et0(hargreaves_monthly(climate))
        return calculator.compute(climate).drop_vars(["month"], errors="ignore")


_KANSAS = [-1, 2, 7, 13, 18, 24, 27, 26, 21, 14, 6, 0]
_WINTER = {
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


def test_a_winter_season_alone_is_scored():
    profile = {"climate_envelope": {"winter_season": _WINTER, "thresholds": {}}}
    result = compute_envelope(profile, _SeasonalSource({}, _KANSAS, 50.0), REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1.0, abs=0.01)


def test_with_both_seasons_the_better_one_counts():
    # GAEZ v4's wheat is "the better of" spring and winter wheat.
    dry_spring = {**_SEASON}  # monthly rain of 0 mm fails the Ecocrop season
    profile = {
        "climate_envelope": {
            "growing_season": dry_spring,
            "winter_season": _WINTER,
            "thresholds": {},
        }
    }
    result = compute_envelope(profile, _SeasonalSource({}, _KANSAS, 0.0), REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(1.0, abs=0.01)
    tropics = _SeasonalSource({}, [20] * 12, 150.0)  # no winter: the Ecocrop season decides
    alone = compute_envelope(_season_profile({}), tropics, REGION, TIME_RANGE)
    both = compute_envelope(profile, tropics, REGION, TIME_RANGE)
    np.testing.assert_allclose(both.values, alone.values)


def test_a_winter_season_is_kept_out_of_the_thermal_climates_it_names():
    # GAEZ v4 Table A4-6.1 keeps winter wheat to the subtropics and temperate zone;
    # the rule applied to Kansas, a temperate climate (seven months above 10 °C).
    from groundshift.core.envelope.climate_envelope import scored_variables

    def winter(**extra):
        return {"climate_envelope": {"winter_season": {**_WINTER, **extra}, "thresholds": {}}}

    source = _SeasonalSource({"altitude_m": 400.0}, _KANSAS, 50.0)
    kept_out = winter(not_in=["temperate"])
    assert float(compute_envelope(winter(), source, REGION, TIME_RANGE).mean()) > 0.99
    assert float(compute_envelope(kept_out, source, REGION, TIME_RANGE).mean()) == 0.0
    # The winter test's snow balance reads ET0 (GAEZ v4 Ch. 3), so its source is named.
    assert scored_variables(kept_out) == ["altitude_m", "reference_et0"]
    assert scored_variables(winter()) == ["reference_et0"]


def test_the_better_season_is_still_held_to_the_thresholds():
    source = _SeasonalSource({"altitude_m": 3000.0}, _KANSAS, 50.0)
    profile = {
        "climate_envelope": {"winter_season": _WINTER, "thresholds": {"altitude_m": _ALTITUDE}}
    }
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == pytest.approx(0.5)


# --- gaez_seasons: GAEZ v4's sub-tropical wheat, kept out of the tropical lowland

_SUBTROPICAL = {
    "method": "gaez_profile",
    "name": "sub-tropical wheat",
    "trend": "downward",
    "lgpt5_min_days": 365,
    "not_in": ["tropical lowland"],
    "cycles": [
        {"days": 105, "heat_units": [1400, 1500, 2050, 2300]},
        {"days": 150, "heat_units": [1700, 1800, 2500, 2900]},
    ],
    "constraints": [{"days_in": ["L1a", "L1b"], "at_most": [0, 0, 0]}],
}
_SANLIURFA = [5.4, 7, 11, 16, 22, 28, 32, 31, 26, 19, 12, 7]


def _subtropical_profile(season=_SUBTROPICAL, **seasons):
    return {"climate_envelope": {"gaez_seasons": [season], **seasons, "thresholds": {}}}


def test_a_subtropical_season_scores_a_mild_winter_that_the_others_miss():
    # GAEZ v4's wheat is the better of spring (with sub-tropical) and winter wheat.
    source = _SeasonalSource({"altitude_m": 400.0}, _SANLIURFA, 0.0)
    winter_only = {"climate_envelope": {"winter_season": _WINTER, "thresholds": {}}}
    assert float(compute_envelope(winter_only, source, REGION, TIME_RANGE).mean()) == 0.0
    both = _subtropical_profile(winter_season=_WINTER)
    assert float(compute_envelope(both, source, REGION, TIME_RANGE).mean()) > 0.99


_SEASONAL_LOWLAND = [18.5, 19, 21, 23, 25, 26, 26, 25, 24, 22, 20, 19]  # coldest 18.5, mean 22.4


@pytest.mark.parametrize(
    "tavg, altitude, lowland",
    [
        # Every month above 18 °C at sea level, annual mean above 20: tropical lowland.
        (20.5, 0.0, True),
        (_SEASONAL_LOWLAND, 0.0, True),
        # 15 °C at 600 m is 18.3 °C at sea level: tropical, but a highland (mean 15).
        (15.0, 600.0, False),
        # At 500 m, 17.75 °C: not tropical at all.
        (15.0, 500.0, False),
    ],
)
def test_the_subtropical_season_is_not_scored_in_the_tropical_lowland(tavg, altitude, lowland):
    # GAEZ v4 Table A4-6.1: sub-tropical wheat is allowed in the tropical highland,
    # not the lowland (Table 3-1).
    monthly = tavg if isinstance(tavg, list) else [tavg] * 12
    source = _SeasonalSource({"altitude_m": altitude}, monthly, 0.0)
    unmasked = compute_envelope(
        _subtropical_profile({**_SUBTROPICAL, "not_in": []}), source, REGION, TIME_RANGE
    )
    masked = compute_envelope(_subtropical_profile(), source, REGION, TIME_RANGE)
    assert float(unmasked.mean()) > 0.5
    assert float(masked.mean()) == (0.0 if lowland else float(unmasked.mean()))


def test_a_cell_without_altitude_cannot_be_placed_and_is_not_scored():
    class _Coast(_SeasonalSource):
        def fetch(self, variable, region, time_range):
            values = np.full((4, 4), 400.0)
            values[0, 0] = np.nan  # a coastal cell the elevation data leaves out
            return xr.DataArray(values, dims=("y", "x"))

    result = compute_envelope(
        _subtropical_profile(), _Coast({}, _SANLIURFA, 0.0), REGION, TIME_RANGE
    ).values
    assert np.isnan(result[0, 0])
    assert np.all(result.ravel()[1:] > 0.99)


def test_without_altitude_the_climate_cannot_be_told_and_the_run_stops():
    source = _SeasonalSource({}, _SANLIURFA, 0.0)
    with pytest.raises(KeyError):
        compute_envelope(_subtropical_profile(), source, REGION, TIME_RANGE)


def test_altitude_is_named_among_the_scored_variables_when_the_climate_needs_it():
    from groundshift.core.envelope.climate_envelope import scored_variables

    assert scored_variables(_subtropical_profile()) == ["altitude_m"]
    assert scored_variables(_subtropical_profile({**_SUBTROPICAL, "not_in": []})) == []


# --- water_balance: each season judged on GAEZ v4's crop water balance

_WATER_BALANCE = {
    "method": "gaez",
    "soil_water_mm": 100.0,
    "depletion_fraction": 0.55,
    "crop_types": {
        "winter wheat": {
            "stages_pct": [15, 30, 0, 12, 23, 20],
            "kc": [0.40, 1.15, 0.30],
            "ky": [0.20, 0.20, 0.20, 0.60, 0.50, 0.20],
            "ky_total": 1.05,
        },
        "spring wheat": {
            "stages_pct": [15, 25, 0, 13, 27, 20],
            "kc": [0.30, 1.10, 0.30],
            "ky": [0.20, 0.20, 0.20, 0.65, 0.55, 0.20],
            "ky_total": 1.15,
        },
    },
}


def _watered(**seasons):
    return {"climate_envelope": {"water_balance": _WATER_BALANCE, **seasons, "thresholds": {}}}


def test_each_season_carries_the_water_type_it_names():
    from groundshift.core.envelope.climate_envelope import profile_seasons

    profile = _watered(
        growing_season={**_SEASON, "water": "spring wheat"},
        winter_season={**_WINTER, "water": "winter wheat"},
        gaez_seasons=[{**_SUBTROPICAL, "water": "spring wheat"}],
    )
    named = [(label, season.water.name) for label, season in profile_seasons(profile)]
    assert named == [
        ("growing season", "spring wheat"),
        ("winter season", "winter wheat"),
        ("sub-tropical wheat", "spring wheat"),
    ]


def test_without_a_water_balance_the_seasons_judge_temperature_only():
    from groundshift.core.envelope.climate_envelope import profile_seasons

    profile = {"climate_envelope": {"winter_season": _WINTER, "thresholds": {}}}
    assert [season.water for _, season in profile_seasons(profile)] == [None]


@pytest.mark.parametrize(("prec", "low", "high"), [(0.0, 0.0, 0.0), (300.0, 0.99, 1.0)])
def test_a_watered_winter_season_needs_the_rain(prec, low, high):
    profile = _watered(winter_season={**_WINTER, "water": "winter wheat"})
    result = compute_envelope(profile, _SeasonalSource({}, _KANSAS, prec), REGION, TIME_RANGE)
    assert low <= float(result.mean()) <= high


def test_a_watered_subtropical_season_is_still_kept_out_of_the_tropical_lowland():
    profile = _watered(gaez_seasons=[{**_SUBTROPICAL, "water": "spring wheat"}])
    source = _SeasonalSource({"altitude_m": 0.0}, _SEASONAL_LOWLAND, 300.0)
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == 0.0


_RAIN = {"viable_min": 300.0, "optimal_min": 750.0, "optimal_max": 900.0, "viable_max": 1600.0}


@pytest.mark.parametrize("where", ["thresholds", "season"])
def test_a_shortfall_judged_twice_is_refused(where):
    # A water balance and a rainfall lower limit both judge too little rain; a run
    # picks one with for_water_regime (core/envelope/water.py).
    profile = _watered(growing_season={**_SEASON, "water": "spring wheat"})
    if where == "thresholds":
        del profile["climate_envelope"]["growing_season"]["season_rain_mm"]
        profile["climate_envelope"]["thresholds"] = {"annual_precipitation_mm": _RAIN}
    source = _MonthlySource({"annual_precipitation_mm": 800.0}, tavg=18.0, prec=150.0)
    with pytest.raises(ValueError, match="for_water_regime"):
        compute_envelope(profile, source, REGION, TIME_RANGE)


def test_a_balance_with_only_the_upper_rainfall_limits_is_scored():
    from groundshift.core.envelope.water import for_water_regime

    profile = _watered(growing_season={**_SEASON, "water": "spring wheat"})
    profile["climate_envelope"]["thresholds"] = {"annual_precipitation_mm": _RAIN}
    scored = for_water_regime(profile, "rainfed")
    wet = _MonthlySource({"annual_precipitation_mm": 3000.0}, tavg=18.0, prec=250.0)
    assert float(compute_envelope(scored, wet, REGION, TIME_RANGE).mean()) == 0.0


def test_every_gaez_season_is_scored_and_the_best_counts():
    # Two GAEZ crop types: one too cold for the place, one that suits it.
    source = _SeasonalSource({"altitude_m": 400.0}, _SANLIURFA, 0.0)
    cold = {**_SUBTROPICAL, "name": "too cold", "cycles": [
        {"days": 105, "heat_units": [9000, 9100, 9200, 9300]}
    ]}  # fmt: skip
    alone = compute_envelope(_subtropical_profile(cold), source, REGION, TIME_RANGE)
    assert float(alone.mean()) == 0.0
    profile = {"climate_envelope": {"gaez_seasons": [cold, _SUBTROPICAL], "thresholds": {}}}
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) > 0.99


def test_the_seasons_are_scored_at_the_same_time_and_combined_in_order(monkeypatch):
    # Each season in its own thread; the best is taken in the profile's order, as
    # one at a time would, so the result is the same to the last bit.
    import threading

    from groundshift.core.envelope import climate_envelope

    source = _SeasonalSource({"altitude_m": 400.0}, _SANLIURFA, 0.0)
    cold = {**_SUBTROPICAL, "name": "too cold", "cycles": [
        {"days": 105, "heat_units": [9000, 9100, 9200, 9300]}
    ]}  # fmt: skip
    profile = {"climate_envelope": {"gaez_seasons": [cold, _SUBTROPICAL], "thresholds": {}}}
    one_by_one = compute_envelope(profile, source, REGION, TIME_RANGE)
    together = threading.Barrier(2, timeout=10)
    score = climate_envelope._kept_to_its_climates

    def once_both_are_running(*args):
        together.wait()  # raises BrokenBarrierError if the seasons run one by one
        return score(*args)

    monkeypatch.setattr(climate_envelope, "_kept_to_its_climates", once_both_are_running)
    at_once = compute_envelope(profile, source, REGION, TIME_RANGE)
    xr.testing.assert_identical(at_once, one_by_one)


# --- agro_climatic_constraints: each season judged on GAEZ v4's fc3 for its crop type

_AGC = {"method": "gaez", "input_level": "intermediate"}
_CROPS = {
    "growing_season": "Spring wheat",
    "winter_season": "Winter wheat",
    "gaez_seasons": "Wheat (subtropical cultivars)",
}


def _constrained(tmp_path, monkeypatch, loss=0.0, frost=None, **seasons):
    from groundshift.core.envelope import agro_climatic
    from tests.unit.gaez_tables import cycle_names, write_tables

    profile = _watered(**seasons)
    profile["climate_envelope"]["agro_climatic_constraints"] = dict(_AGC)
    pairs = set()
    for key, value in seasons.items():
        for block in value if isinstance(value, list) else [value]:
            block["agro_climatic"] = _CROPS[key]
            pairs |= {(_CROPS[key], c) for c in cycle_names(block)}
    monkeypatch.setattr(agro_climatic, "DATA_DIR", write_tables(tmp_path, pairs, loss, frost))
    return profile


def test_each_season_carries_the_gaez_crop_type_it_names(tmp_path, monkeypatch):
    from groundshift.core.envelope.climate_envelope import profile_seasons
    from groundshift.core.envelope.crop_water import SoilWater

    profile = _constrained(
        tmp_path,
        monkeypatch,
        growing_season={**_SEASON, "water": "spring wheat"},
        winter_season={**_WINTER, "water": "winter wheat"},
        gaez_seasons=[{**_SUBTROPICAL, "water": "spring wheat"}],
    )
    seasons = [season.wetness for _, season in profile_seasons(profile)]
    assert [w.crop for w in seasons] == list(_CROPS.values())
    assert {(w.regime, w.input_level, w.soil) for w in seasons} == {
        ("rainfed", "intermediate", SoilWater(100.0, 0.55))
    }


def test_an_irrigated_profile_reads_the_irrigated_tables(tmp_path, monkeypatch):
    from groundshift.core.envelope.climate_envelope import profile_seasons

    profile = _constrained(tmp_path, monkeypatch, winter_season=dict(_WINTER))
    profile["climate_envelope"]["agro_climatic_constraints"]["regime"] = "irrigated"
    assert profile_seasons(profile)[0][1].wetness.regime == "irrigated"


def test_a_cycle_the_tables_lack_is_refused_before_scoring(tmp_path, monkeypatch):
    from groundshift.core.envelope.climate_envelope import profile_seasons

    profile = _constrained(tmp_path, monkeypatch, winter_season=dict(_WINTER))
    profile["climate_envelope"]["winter_season"]["agro_climatic"] = "Durum wheat"
    with pytest.raises(ValueError, match="Durum wheat"):
        profile_seasons(profile)


def test_without_the_downloaded_tables_the_run_says_how_to_get_them(tmp_path, monkeypatch):
    from groundshift.core.envelope import agro_climatic
    from groundshift.core.envelope.climate_envelope import profile_seasons

    profile = _constrained(tmp_path, monkeypatch, winter_season=dict(_WINTER))
    monkeypatch.setattr(agro_climatic, "DATA_DIR", tmp_path / "nowhere")
    with pytest.raises(ValueError, match="download_gaez_tables"):
        profile_seasons(profile)


@pytest.mark.parametrize(("loss", "expected"), [(0.0, 1.0), (50.0, 0.125)])
def test_a_season_is_scored_with_its_losses(tmp_path, monkeypatch, loss, expected):
    # Wet 300 mm a month: water never short. b, c and d each lose `loss` percent,
    # (1 - 0.5) ** 3 = 0.125 at 50%; no frost ("n.a.").
    profile = _constrained(
        tmp_path, monkeypatch, loss, winter_season={**_WINTER, "water": "winter wheat"}
    )
    alone = compute_envelope(
        _watered(winter_season={**_WINTER, "water": "winter wheat"}),
        _SeasonalSource({}, _KANSAS, 300.0),
        REGION,
        TIME_RANGE,
    )
    result = compute_envelope(profile, _SeasonalSource({}, _KANSAS, 300.0), REGION, TIME_RANGE)
    assert float(result.mean()) == pytest.approx(expected * float(alone.mean()))


def test_too_much_rain_judged_twice_is_refused(tmp_path, monkeypatch):
    # fc3 judges a long wet season; a rainfall total's upper side judges it again.
    profile = _constrained(
        tmp_path, monkeypatch, growing_season={**_SEASON, "water": "spring wheat"}
    )
    season = profile["climate_envelope"]["growing_season"]
    season["season_rain_mm"] = {**_RAIN, "viable_min": -np.inf, "optimal_min": -np.inf}
    source = _MonthlySource({}, tavg=18.0, prec=150.0)
    with pytest.raises(ValueError, match="too much rain twice"):
        compute_envelope(profile, source, REGION, TIME_RANGE)


# --- GAEZ perennials: scored over the year, with the humidity the source holds

_COCOA = {
    "method": "gaez_perennial",
    "name": "cocoa (comun)",
    "cycle_days": 300,
    "heat_units": [7750, 8500, 9750, 10950],
    "not_in": ["tropical highland", "temperate", "boreal", "arctic"],
    "constraints": [{"days_in": ["L1a", "L1b"], "at_most": [0.167, 0.5, 0.667]}],
    "humidity": [
        {"variable": "relative_humidity_fraction", "at_least": [0.70, 0.60, 0.60]},
        {"variable": "relative_humidity_lowest_month_fraction", "at_least": [0.50, 0.45, 0.40]},
    ],
}
_HUMID = {
    "altitude_m": 100.0,
    "relative_humidity_fraction": 0.65,
    "relative_humidity_lowest_month_fraction": 0.68,
}


def _perennial(**block):
    return {"climate_envelope": {"gaez_seasons": [{**_COCOA, **block}]}}


def test_a_perennial_is_scored_with_the_humidity_its_source_holds():
    source = _SeasonalSource(_HUMID, [25.0] * 12, 200.0)
    result = compute_envelope(_perennial(), source, REGION, TIME_RANGE)
    # RHavg 0.65: between the sub-optimum 0.6 and the optimum 0.7, Type A.
    assert float(result.mean()) == pytest.approx(0.875)


def test_a_perennial_is_kept_out_of_the_thermal_climates_it_names():
    source = _SeasonalSource(_HUMID, [25.0] * 12, 200.0)
    kept_out = _perennial(not_in=["tropical lowland"])
    assert float(compute_envelope(kept_out, source, REGION, TIME_RANGE).max()) == 0.0


def test_a_season_scored_on_a_grid_without_coordinates_invents_none():
    # A season once gave its score coordinates 0..n-1 where the climate had none,
    # so the grid guard could no longer tell it from a placed grid.
    winter = {"climate_envelope": {"winter_season": {**_WINTER, "not_in": ["tropical lowland"]}}}
    cases = [
        (winter, _SeasonalSource({"altitude_m": 400.0}, _KANSAS, 50.0)),
        (_subtropical_profile(), _SeasonalSource({"altitude_m": 400.0}, _SANLIURFA, 0.0)),
        (_perennial(), _SeasonalSource(_HUMID, [25.0] * 12, 200.0)),
    ]
    for profile, source in cases:
        assert dict(compute_envelope(profile, source, REGION, TIME_RANGE).coords) == {}


def test_a_perennials_humidity_is_named_among_the_scored_variables():
    from groundshift.core.envelope.climate_envelope import scored_variables

    assert scored_variables(_perennial()) == [
        "altitude_m",
        "relative_humidity_fraction",
        "relative_humidity_lowest_month_fraction",
    ]


def test_et0_is_named_among_the_scored_variables_when_anything_reads_it():
    from groundshift.core.envelope.climate_envelope import scored_variables, uses_et0

    dry = {"climate_envelope": {"thresholds": {"dry_months": {}}}}
    assert uses_et0(dry) and scored_variables(dry) == ["dry_months", "reference_et0"]
    temperature = {"climate_envelope": {"thresholds": {"mean_annual_temp_c": {}}}}
    assert not uses_et0(temperature)
    assert not uses_et0({"crop_id": "no envelope"})


def test_a_source_without_humidity_stops_a_perennial_that_needs_it():
    from groundshift.core.envelope.climate_source import UnsupportedVariableError

    class _NoHumidity(_SeasonalSource):
        def fetch(self, variable, region, time_range):
            if "humidity" in variable:
                raise UnsupportedVariableError(variable)
            return super().fetch(variable, region, time_range)

    source = _NoHumidity(_HUMID, [25.0] * 12, 200.0)
    with pytest.raises(UnsupportedVariableError, match="relative_humidity_fraction"):
        compute_envelope(_perennial(), source, REGION, TIME_RANGE)


def test_a_perennial_carries_the_reference_soil_and_its_frost_row(tmp_path, monkeypatch):
    from groundshift.core.envelope import agro_climatic
    from groundshift.core.envelope.climate_envelope import profile_seasons
    from groundshift.core.envelope.crop_water import SoilWater
    from tests.unit.gaez_tables import write_tables

    pairs = {("Cocoa (comun)", "300"), ("Cocoa (comun)", "365")}
    monkeypatch.setattr(agro_climatic, "DATA_DIR", write_tables(tmp_path, pairs))
    block = {
        **_COCOA,
        "water": {"harvest_index": [90, 180]},
        "agro_climatic": "Cocoa (comun)",
        "frost_cycle_days": 365,
    }
    profile = {
        "climate_envelope": {
            "water_balance": {"method": "gaez", "soil_water_mm": 100.0, "depletion_fraction": 0.5},
            "agro_climatic_constraints": dict(_AGC),
            "gaez_seasons": [block],
        }
    }
    ((_, season),) = profile_seasons(profile)
    assert season.water.soil == SoilWater(100.0, 0.5)
    assert (season.water.alpha, season.water.beta) == (90.0, 180.0)
    assert season.wetness.frost_cycle == "365"
    source = _SeasonalSource(_HUMID, [25.0] * 12, 200.0)
    assert float(compute_envelope(profile, source, REGION, TIME_RANGE).mean()) == pytest.approx(
        0.875
    )
