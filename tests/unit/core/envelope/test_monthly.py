"""Climate variables computed from 12 months of minimum/maximum temperature and rainfall.

The definitions reproduce WorldClim's published bioclim layers exactly: checked
on all 808,053 land cells of the 10′ grid, the mean temperature is the mean of
(tmin + tmax) / 2 and quarters wrap around the year (Dec–Jan–Feb is a quarter).
Getting either wrong shifts the warmest quarter by up to 8 °C.
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.climate_source import UnsupportedVariableError
from groundshift.core.envelope.monthly import BIOCLIM, Calculator, MonthlyClimate
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from tests.unit.core.envelope.climate_factory import months_on_cell


def _monthly(values: list[float]) -> xr.DataArray:
    return months_on_cell(values)


def _climate(tmin, tmax, prec) -> MonthlyClimate:
    return MonthlyClimate(tmin=_monthly(tmin), tmax=_monthly(tmax), prec=_monthly(prec))


def _value(variable: str, climate: MonthlyClimate) -> float:
    return float(BIOCLIM[variable].compute(climate).squeeze())


# A southern-hemisphere cell: warmest in Dec, Jan, Feb, so its warmest
# quarter only exists if quarters wrap around the year.
_TMIN = [20, 19, 16, 12, 8, 5, 4, 5, 8, 12, 16, 19]
_TMAX = [32, 31, 28, 24, 20, 17, 16, 17, 20, 24, 28, 31]
_PREC = [100, 90, 80, 60, 40, 20, 10, 20, 40, 60, 80, 100]
SOUTHERN = _climate(_TMIN, _TMAX, _PREC)


def test_months_must_be_twelve():
    eleven = _monthly(list(range(12))).isel(month=slice(0, 11))
    with pytest.raises(ValueError, match="12 months"):
        MonthlyClimate(tmin=eleven, tmax=eleven, prec=eleven)


def test_mean_annual_temperature_is_the_mean_of_monthly_midpoints():
    expected = np.mean([(lo + hi) / 2 for lo, hi in zip(_TMIN, _TMAX, strict=True)])
    assert _value("mean_annual_temp_c", SOUTHERN) == pytest.approx(expected)


def test_warmest_month_max_is_the_highest_monthly_maximum():
    assert _value("warmest_month_max_temp_c", SOUTHERN) == pytest.approx(32.0)


def test_coldest_month_min_is_the_lowest_monthly_minimum():
    # bio 6: the coldest nights' month, where frost risk shows.
    assert _value("coldest_month_min_temp_c", SOUTHERN) == pytest.approx(4.0)


def test_annual_precipitation_is_the_sum_of_the_months():
    assert _value("annual_precipitation_mm", SOUTHERN) == pytest.approx(sum(_PREC))


def test_warmest_quarter_wraps_around_the_year():
    # Dec-Jan-Feb midpoints: (19+31)/2, (20+32)/2, (19+31)/2 = 25, 26, 25.
    assert _value("warmest_quarter_temp_c", SOUTHERN) == pytest.approx((25 + 26 + 25) / 3)


def test_a_missing_month_makes_the_cell_missing_rather_than_a_smaller_total():
    prec = list(_PREC)
    prec[5] = np.nan
    climate = _climate(_TMIN, _TMAX, prec)
    assert np.isnan(_value("annual_precipitation_mm", climate))


@pytest.mark.parametrize("variable", sorted(BIOCLIM))
def test_every_variable_states_its_definition(variable):
    assert BIOCLIM[variable].definition


# --- MonthlyClimateSource: any monthly provider + the calculators = a ClimateDataSource


class _FakeProvider:
    def __init__(self, climate: MonthlyClimate) -> None:
        self.climate = climate
        self.calls = 0
        self.time_ranges = []

    def monthly(self, region, time_range):
        self.calls += 1
        self.time_ranges.append(time_range)
        return self.climate

    def provenance(self) -> str:
        return "Fake monthly climate, 1981-2000 average"


def _source(provider):
    from groundshift.core.envelope.monthly_source import MonthlyClimateSource

    return MonthlyClimateSource(provider)


def _region():
    from groundshift.models.bounding_box import BoundingBox

    return BoundingBox(min_lon=-1.0, min_lat=-1.0, max_lon=1.0, max_lat=1.0)


def _time_range():
    from datetime import datetime

    from groundshift.models.time_range import TimeRange

    return TimeRange(start=datetime(1981, 1, 1), end=datetime(2000, 12, 31))


def test_source_computes_the_requested_variable_from_the_providers_months():
    result = _source(_FakeProvider(SOUTHERN)).fetch(
        "warmest_month_max_temp_c", _region(), _time_range()
    )
    assert float(result.squeeze()) == pytest.approx(32.0)


def test_source_refuses_a_variable_it_cannot_compute():
    from groundshift.core.envelope.climate_source import UnsupportedVariableError

    with pytest.raises(UnsupportedVariableError, match="altitude_m"):
        _source(_FakeProvider(SOUTHERN)).fetch("altitude_m", _region(), _time_range())


def test_source_reads_the_months_once_per_region():
    provider = _FakeProvider(SOUTHERN)
    source = _source(provider)
    for variable in BIOCLIM:
        source.fetch(variable, _region(), _time_range())
    assert provider.calls == 1


def test_threads_asking_at_once_read_the_months_once():
    # A profile's seasons are scored in threads (climate_envelope.py): the first
    # reads the months, the others wait for them rather than reading them again.
    import time
    from concurrent.futures import ThreadPoolExecutor

    class _Slow(_FakeProvider):
        def monthly(self, region, time_range):
            time.sleep(0.2)
            return super().monthly(region, time_range)

    provider = _Slow(SOUTHERN)
    source = _source(provider)
    args = ("mean_annual_temp_c", _region(), _time_range())
    with ThreadPoolExecutor(4) as pool:
        asked = [pool.submit(source.fetch, *args) for _ in range(4)]
    for one in asked:
        one.result()  # raises what its thread raised
    assert provider.calls == 1


def test_season_scores_computed_at_once_are_capped(monkeypatch):
    # Each season score holds its daily grids while it runs; across a run's threads
    # (seasons, climate models) only so many run together.
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from groundshift.core.envelope import monthly_source
    from groundshift.core.envelope.monthly import Calculator

    monkeypatch.setattr(monthly_source, "_computing", threading.BoundedSemaphore(2))
    lock, running, most = threading.Lock(), [0], [0]
    # Nobody goes on until two are in together, however slow the machine; the sleep
    # after it leaves time for a third, were one let in.
    together = threading.Barrier(2, timeout=30)

    def busy(climate):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        together.wait()
        time.sleep(0.1)
        with lock:
            running[0] -= 1
        return climate.tavg

    source = _source(_FakeProvider(SOUTHERN))
    args = (Calculator(busy, "busy"), _region(), _time_range())
    with ThreadPoolExecutor(6) as pool:
        asked = [pool.submit(source.compute, *args) for _ in range(6)]
    for one in asked:
        one.result()
    assert most[0] == 2


def test_the_cap_is_the_cores_up_to_eight():
    # Measured on a maize projection over Ethiopia, 12 cores (December 23, 2026):
    # 8 at once ran fastest; 20 at once was slower and held 6.3 GB.
    import os

    from groundshift.core.envelope.monthly_source import COMPUTE_AT_ONCE

    assert COMPUTE_AT_ONCE == min(8, os.cpu_count() or 1)


def test_source_passes_the_time_range_to_the_provider():
    # Projections choose their scenario and period from it.
    provider = _FakeProvider(SOUTHERN)
    _source(provider).fetch("mean_annual_temp_c", _region(), _time_range())
    assert provider.time_ranges == [_time_range()]


def test_a_different_scenario_or_period_is_read_again_not_served_from_cache():
    from datetime import datetime

    from groundshift.models.time_range import TimeRange

    def projection(scenario, horizon):
        return TimeRange(
            start=datetime(2015, 1, 1),
            end=datetime(2100, 12, 31),
            scenario=scenario,
            horizon_year=horizon,
        )

    provider = _FakeProvider(SOUTHERN)
    source = _source(provider)
    for time_range in (projection("ssp245", 2060), projection("ssp585", 2060)):
        source.fetch("mean_annual_temp_c", _region(), time_range)
    source.fetch("mean_annual_temp_c", _region(), projection("ssp585", 2100))
    assert provider.calls == 3


def test_provenance_names_the_data_and_how_variables_were_computed():
    assert _source(_FakeProvider(SOUTHERN)).provenance() == (
        "Fake monthly climate, 1981-2000 average; "
        "variables computed with WorldClim's bioclim definitions"
    )


# --- Static variables (elevation) do not depend on the period


class _FakeStatic:
    def __init__(self) -> None:
        self.requested: list[str] = []

    def fetch(self, variable, region, time_range):
        self.requested.append(variable)
        return xr.DataArray(np.full((1, 1), 1800.0), dims=("y", "x"))

    def provenance(self) -> str:
        return "WorldClim 2.1 elevation"


def _source_with_static(static):
    from groundshift.core.envelope.monthly_source import MonthlyClimateSource

    return MonthlyClimateSource(_FakeProvider(SOUTHERN), static=static)


def test_altitude_comes_from_the_static_source():
    result = _source_with_static(_FakeStatic()).fetch("altitude_m", _region(), _time_range())
    assert float(result.squeeze()) == pytest.approx(1800.0)


def test_climate_variables_never_fall_back_to_the_static_source():
    # A static source could serve 1970-2000 temperatures; mixing them into a
    # 1981-2000 baseline would be silent and wrong.
    static = _FakeStatic()
    source = _source_with_static(static)
    with pytest.raises(UnsupportedVariableError):
        source.fetch("coldest_quarter_temp_c", _region(), _time_range())
    source.fetch("mean_annual_temp_c", _region(), _time_range())
    assert static.requested == []


def test_provenance_names_the_static_source_when_there_is_one():
    assert (
        _source_with_static(_FakeStatic())
        .provenance()
        .endswith("; altitude from WorldClim 2.1 elevation")
    )


# --- Held variables (humidity) come from one period, named as held


class _FakeHeld:
    def __init__(self) -> None:
        self.requested: list[str] = []

    def fetch(self, variable, region, time_range):
        self.requested.append(variable)
        return xr.DataArray(np.full((1, 1), 0.75), dims=("y", "x"))

    def provenance(self) -> str:
        return "relative humidity from 1970-2000 normals, held for every period"


def test_relative_humidity_comes_from_the_held_source():
    from groundshift.core.envelope.humidity import HELD_VARIABLES

    held = _FakeHeld()
    source = MonthlyClimateSource(_FakeProvider(SOUTHERN), held=held)
    for variable in HELD_VARIABLES:
        assert float(source.fetch(variable, _region(), _time_range()).squeeze()) == 0.75
    assert held.requested == list(HELD_VARIABLES)


def test_without_a_held_source_humidity_is_refused_by_name():
    with pytest.raises(UnsupportedVariableError, match="relative_humidity_fraction"):
        _source(_FakeProvider(SOUTHERN)).fetch(
            "relative_humidity_fraction", _region(), _time_range()
        )


def test_climate_variables_never_come_from_the_held_source():
    held = _FakeHeld()
    source = MonthlyClimateSource(_FakeProvider(SOUTHERN), held=held)
    source.fetch("mean_annual_temp_c", _region(), _time_range())
    assert held.requested == []


def test_provenance_for_names_held_humidity_only_when_scored():
    source = MonthlyClimateSource(_FakeProvider(SOUTHERN), held=_FakeHeld())
    held_line = "; relative humidity from 1970-2000 normals, held for every period"
    assert source.provenance_for(["relative_humidity_fraction"]).endswith(held_line)
    assert "humidity" not in source.provenance_for(["mean_annual_temp_c"])
    assert source.provenance().endswith(held_line)


# --- Derived variables come from the run's calculator settings


def _source_with(calculators):
    from groundshift.core.envelope.monthly_source import MonthlyClimateSource

    return MonthlyClimateSource(_FakeProvider(SOUTHERN), calculators=calculators)


_ALWAYS_THREE = {
    **BIOCLIM,
    "dry_months": Calculator(
        lambda c: xr.full_like(c.prec.isel(month=0), 3.0), "months that are dry, for the test"
    ),
}


def test_source_computes_a_derived_variable_from_the_calculators_it_is_given():
    result = _source_with(_ALWAYS_THREE).fetch("dry_months", _region(), _time_range())
    assert float(result.squeeze()) == 3.0


def test_without_calculator_settings_only_bioclim_variables_are_known():
    # No silent default definition: a derived variable needs the settings.
    with pytest.raises(UnsupportedVariableError, match="dry_months"):
        _source(_FakeProvider(SOUTHERN)).fetch("dry_months", _region(), _time_range())


def test_provenance_states_each_derived_variables_definition():
    assert _source_with(_ALWAYS_THREE).provenance() == (
        "Fake monthly climate, 1981-2000 average; "
        "variables computed with WorldClim's bioclim definitions; "
        "dry_months: months that are dry, for the test"
    )


# --- Growing-season temperature (Jones): April-October north, October-April south


def _at_latitude(values, latitude):
    return months_on_cell(values, y=latitude)


def _gst(tavg_by_month, latitude):
    from groundshift.core.envelope.monthly import growing_season_temp

    t = _at_latitude(tavg_by_month, latitude)
    zero = _at_latitude([0] * 12, latitude)
    return float(growing_season_temp(MonthlyClimate(tmin=t, tmax=t, prec=zero)).squeeze())


_MONTHLY_TAVG = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


def test_growing_season_is_april_to_october_in_the_north():
    assert _gst(_MONTHLY_TAVG, 45.0) == pytest.approx(np.mean([4, 5, 6, 7, 8, 9, 10]))


def test_growing_season_is_october_to_april_in_the_south():
    assert _gst(_MONTHLY_TAVG, -33.0) == pytest.approx(np.mean([10, 11, 12, 1, 2, 3, 4]))


def test_a_missing_growing_season_month_makes_the_cell_missing():
    values = list(_MONTHLY_TAVG)
    values[6] = np.nan
    assert np.isnan(_gst(values, 45.0))


def test_growing_season_temperature_is_a_shipped_variable_citing_jones():
    from groundshift.core.envelope.calculators import load_calculators

    calculator = load_calculators()["growing_season_temp_c"]
    assert "Jones" in calculator.definition
    assert "April-October" in calculator.definition


# --- Air frost index: GAEZ v4's permafrost zones (Ch. 3, Nelson and Outcalt 1987)


def _frost_index(tavg_by_month):
    from groundshift.core.envelope.monthly import frost_index

    t = _monthly(tavg_by_month)
    return float(frost_index(MonthlyClimate(tmin=t, tmax=t, prec=_monthly([0] * 12))).squeeze())


def test_a_year_without_a_month_at_or_below_0_c_has_a_frost_index_of_0():
    assert _frost_index([1] * 12) == 0.0


def test_the_frost_index_weighs_freezing_against_thawing_degree_days():
    # FI = DDF^0.5 / (DDF^0.5 + DDT^0.5), DDF and DDT the degree-days of the months
    # at or below and above 0 °C. January-June have 181 days, July-December 184.
    fi = _frost_index([-10] * 6 + [10] * 6)
    assert fi == pytest.approx(np.sqrt(1810) / (np.sqrt(1810) + np.sqrt(1840)))


def test_a_long_hard_winter_is_continuous_permafrost():
    # Seven months at -25 °C against five at +10 °C: FI is 0.65, above 0.625,
    # GAEZ's continuous class (Table 3-3).
    assert _frost_index([-25] * 4 + [10] * 5 + [-25] * 3) > 0.625


def test_a_missing_month_makes_the_frost_index_missing():
    values = [-10] * 6 + [10] * 6
    values[3] = np.nan
    assert np.isnan(_frost_index(values))


def test_the_frost_index_is_a_shipped_variable_citing_gaez():
    from groundshift.core.envelope.calculators import load_calculators

    calculator = load_calculators()["frost_index"]
    assert "Nelson and Outcalt" in calculator.definition and "GAEZ v4" in calculator.definition
    assert "gelic" in calculator.caveat


# --- compute: a crop's own calculator over the source's months


def test_a_source_computes_a_calculator_it_was_not_built_with():
    total = Calculator(lambda c: c.prec.sum("month"), "total rain, for the test")
    result = _source(_FakeProvider(SOUTHERN)).compute(total, _region(), _time_range())
    expected = _source(_FakeProvider(SOUTHERN)).fetch(
        "annual_precipitation_mm", _region(), _time_range()
    )
    assert float(result.squeeze()) == pytest.approx(float(expected.squeeze()))


def test_a_source_without_months_cannot_compute():
    from groundshift.core.envelope.climate_source import (
        ClimateDataSource,
        UnsupportedVariableError,
    )

    class _NoMonths(ClimateDataSource):
        def fetch(self, variable, region, time_range):
            raise UnsupportedVariableError(variable)

        def provenance(self):
            return "no months"

    calc = Calculator(lambda c: c.prec.sum("month"), "total rain, for the test")
    with pytest.raises(UnsupportedVariableError, match="monthly climate"):
        _NoMonths().compute(calc, _region(), _time_range())


# --- provenance_for: a result names only the definitions of what it scored


_TWO_DERIVED = {
    **_ALWAYS_THREE,
    "growing_season_temp_c": Calculator(
        lambda c: c.tavg.mean("month"), "growing season, for the test"
    ),
}


def test_provenance_for_names_only_the_derived_variables_scored():
    source = MonthlyClimateSource(
        _FakeProvider(SOUTHERN), static=_FakeStatic(), calculators=_TWO_DERIVED
    )
    text = source.provenance_for(["dry_months", "mean_annual_temp_c"])
    assert "; dry_months: months that are dry, for the test" in text
    assert "growing season, for the test" not in text
    assert "altitude" not in text


def test_provenance_for_names_altitude_only_when_scored():
    source = MonthlyClimateSource(
        _FakeProvider(SOUTHERN), static=_FakeStatic(), calculators=_TWO_DERIVED
    )
    text = source.provenance_for(["altitude_m"])
    assert text.endswith("; altitude from WorldClim 2.1 elevation")
    assert "dry_months" not in text


def test_any_source_without_its_own_answer_gives_its_full_provenance():
    from groundshift.core.envelope.climate_source import ClimateDataSource

    class _Plain(ClimateDataSource):
        def fetch(self, variable, region, time_range):
            raise KeyError(variable)

        def provenance(self):
            return "plain data"

    assert _Plain().provenance_for(["anything_c"]) == "plain data"
