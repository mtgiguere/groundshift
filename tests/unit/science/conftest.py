"""Real climate, offline: CRU TS 4.10 clips (tests/fixtures/cruts/, see NOTICE.md),
with altitude on the same grid from ETOPO1 (tests/fixtures/etopo/) and relative
humidity from the clips' vapour pressure, by the FAO-56 equations the WorldClim
baseline uses (core/envelope/humidity.py).

ET0 is CRU TS's own potential evapotranspiration, which "is calculated using
the Penman-Monteith formula" of FAO-56 from CRU's temperature, vapour pressure
and cloud cover and a static 1961-90 wind field (Harris et al. 2020, Methods).
CRU TS has no radiation or wind for Groundshift's own Penman-Monteith, so the
runs' default method is matched by the dataset's, not recomputed; the equations
are tested against FAO-56's worked examples (tests/unit/core/envelope/test_et0.py).

These tests run the real engine (profiles, calculators, Ecocrop seasons, water
regimes) on real climate in CI, with no data server. CRU's 0.5° grid is
coarser than WorldClim's 10′, so they check what must hold at any resolution
(crop regions score, places a crop cannot grow do not), not exact values; the
WorldClim checks in tests/integration/ stay local.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.calculators import load_calculators
from groundshift.core.envelope.climate_envelope import compute_envelope
from groundshift.core.envelope.climate_source import ClimateDataSource, UnsupportedVariableError
from groundshift.core.envelope.et0 import DAYS_IN_MONTH, Et0Method
from groundshift.core.envelope.humidity import held_humidity, monthly_relative_humidity
from groundshift.core.envelope.monthly import MonthlyClimate, MonthlyClimateProvider
from groundshift.core.envelope.monthly_source import MonthlyClimateSource
from groundshift.core.envelope.water import for_water_regime
from groundshift.core.envelope.yaml_loader import load_profile_from_yaml
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange

FIXTURES = Path(__file__).parents[2] / "fixtures" / "cruts"
ELEVATION = Path(__file__).parents[2] / "fixtures" / "etopo"
PROFILES = Path(__file__).parents[3] / "crop_profiles"
_TIME_RANGE = TimeRange(start=datetime(1981, 1, 1), end=datetime(2000, 12, 31))


class CruFixtureProvider(MonthlyClimateProvider):
    """One place's CRU TS clip as monthly climate (the region is the clip)."""

    def __init__(self, place: str) -> None:
        self._path = FIXTURES / f"{place}.nc"

    def provenance(self) -> str:
        return f"CRU TS 4.10 fixture ({self._path.stem}), 1981-2000 average (0.5°)"

    def monthly(self, region: BoundingBox, time_range: TimeRange) -> MonthlyClimate:
        with xr.open_dataset(self._path) as ds:
            grids = {name: ds[name].astype("float64").load() for name in ("tmin", "tmax", "prec")}
        return MonthlyClimate(**grids)


class EtopoFixtureSource(ClimateDataSource):
    """One place's altitude on its CRU TS clip's grid (the region is the clip)."""

    def __init__(self, place: str) -> None:
        self._path = ELEVATION / f"{place}.nc"

    def provenance(self) -> str:
        return f"ETOPO1 fixture ({self._path.stem}), land mean per 0.5° cell"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        if variable != "altitude_m":
            raise UnsupportedVariableError(variable)
        with xr.open_dataset(self._path) as ds:
            return ds["altitude_m"].astype("float64").load()


class CruHumidityFixture(ClimateDataSource):
    """One place's relative humidity from its CRU TS clip's vapour pressure."""

    def __init__(self, place: str) -> None:
        self._path = FIXTURES / f"{place}.nc"

    def provenance(self) -> str:
        return f"relative humidity from CRU TS 4.10 fixture vapour pressure ({self._path.stem})"

    def fetch(self, variable: str, region: BoundingBox, time_range: TimeRange) -> xr.DataArray:
        with xr.open_dataset(self._path) as ds:
            vapr, tmin, tmax = (
                ds[name].astype("float64").load() for name in ("vapr", "tmin", "tmax")
            )
        return held_humidity(variable, monthly_relative_humidity(vapr, tmin, tmax))


class CruPetFixture(Et0Method):
    """One place's ET0: its CRU TS clip's Penman-Monteith PET, mm/day, times the
    days of each month."""

    def __init__(self, place: str) -> None:
        self._path = FIXTURES / f"{place}.nc"

    def provenance(self) -> str:
        return f"ET0 from CRU TS 4.10 fixture PET, Penman-Monteith ({self._path.stem})"

    def monthly(self, climate: MonthlyClimate, region: BoundingBox) -> xr.DataArray:
        with xr.open_dataset(self._path) as ds:
            pet = ds["pet"].astype("float64").load()
        days = xr.DataArray(list(DAYS_IN_MONTH), dims="month", coords={"month": pet["month"]})
        return pet * days


def fixture_source(place: str, et0: Et0Method | None = None) -> MonthlyClimateSource:
    return MonthlyClimateSource(
        CruFixtureProvider(place),
        static=EtopoFixtureSource(place),
        calculators=load_calculators(),
        held=CruHumidityFixture(place),
        et0=et0 or CruPetFixture(place),
    )


def mean_score(crop: str, place: str, water: str = "rainfed") -> float:
    profile = for_water_regime(load_profile_from_yaml(PROFILES / f"{crop}.yaml"), water)
    source = fixture_source(place)
    region = BoundingBox(min_lon=0.0, min_lat=0.0, max_lon=1.0, max_lat=1.0)  # unused
    return float(np.nanmean(compute_envelope(profile, source, region, _TIME_RANGE).values))


def subtropical_score(crop: str, place: str) -> float:
    """The profile's sub-tropical season alone, with its thermal climates."""
    from groundshift.core.envelope.climate_envelope import profile_season_score

    block = load_profile_from_yaml(PROFILES / f"{crop}.yaml")["climate_envelope"]
    source = fixture_source(place)
    region = BoundingBox(min_lon=0.0, min_lat=0.0, max_lon=1.0, max_lat=1.0)  # unused
    (subtropical,) = [s for s in block["gaez_seasons"] if s["name"] == "sub-tropical wheat"]
    season = profile_season_score(subtropical, source, region, _TIME_RANGE)
    return float(np.nanmean(season.values))


@pytest.fixture
def score():
    return mean_score


@pytest.fixture
def subtropical():
    return subtropical_score
