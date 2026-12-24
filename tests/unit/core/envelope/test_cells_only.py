"""CellsOnlySource: a climate source whose calculators see only some cells."""

from datetime import datetime

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.cells_only import CellsOnlySource
from groundshift.core.envelope.climate_source import ClimateDataSource
from groundshift.core.envelope.gaez_profile import ProfileSeason
from groundshift.core.envelope.monthly import Calculator, MonthlyClimate
from groundshift.models.bounding_box import BoundingBox
from groundshift.models.time_range import TimeRange
from tests.unit.core.envelope.test_gaez_profile import _SANLIURFA, SUBTROPICAL_WHEAT

_REGION = BoundingBox(min_lon=0.0, min_lat=29.0, max_lon=2.0, max_lat=31.0)
_X = [0.5, 1.5]


def _months(per_cell) -> xr.DataArray:
    values = np.stack([np.asarray(v, dtype=float) for v in per_cell], axis=-1)  # (12, cells)
    return xr.DataArray(
        values.reshape(12, 1, len(per_cell)),
        dims=("month", "y", "x"),
        coords={"month": np.arange(1, 13), "y": [30.0], "x": _X[: len(per_cell)]},
    )


class _MonthlySource(ClimateDataSource):
    """Two cells of monthly climate, the second a little warmer."""

    def __init__(self):
        # Sanliurfa's months, which sub-tropical wheat suits, and a little warmer.
        tavg = [np.array(_SANLIURFA, dtype=float), np.array(_SANLIURFA, dtype=float) + 1.0]
        self.climate = MonthlyClimate(
            tmin=_months([t - 5 for t in tavg]),
            tmax=_months([t + 5 for t in tavg]),
            prec=_months([np.full(12, 50.0)] * 2),
            et0=_months([np.full(12, 100.0)] * 2),
        )

    def fetch(self, variable, region, time_range):
        return self.climate.tavg.mean("month") if variable == "t" else None

    def provenance(self):
        return "two cells of test climate"

    def provenance_for(self, variables):
        return f"test climate for {', '.join(variables)}"

    def compute(self, calculator, region, time_range):
        return calculator.compute(self.climate)


def _kept(*cells) -> xr.DataArray:
    return xr.DataArray([list(cells)], dims=("y", "x"), coords={"y": [30.0], "x": _X})


_TIME = TimeRange(start=datetime(1970, 1, 1), end=datetime(2000, 12, 31))


def test_a_calculator_sees_missing_months_outside_the_cells():
    seen = []
    calculator = Calculator(lambda c: seen.append(c) or c.tavg.mean("month"), "mean")
    CellsOnlySource(_MonthlySource(), _kept(True, False)).compute(calculator, _REGION, _TIME)
    climate = seen[0]
    for field in (climate.tmin, climate.tmax, climate.prec, climate.et0):
        assert not np.isnan(field.values[:, 0, 0]).any()
        assert np.isnan(field.values[:, 0, 1]).all()


def test_a_kept_cell_scores_as_it_does_on_the_whole_grid():
    # Every cell is scored on its own months, so a GAEZ season gives the kept
    # cell the same score with or without the other cell.
    source = _MonthlySource()
    calculator = ProfileSeason.from_profile(SUBTROPICAL_WHEAT).calculator()
    whole = source.compute(calculator, _REGION, _TIME)
    kept = CellsOnlySource(source, _kept(False, True)).compute(calculator, _REGION, _TIME)
    assert float(whole.values[0, 1]) > 0.5
    assert float(kept.values[0, 1]) == float(whole.values[0, 1])
    assert np.isnan(kept.values[0, 0])


def test_a_fetched_variable_is_kept_to_the_cells():
    fetched = CellsOnlySource(_MonthlySource(), _kept(True, False)).fetch("t", _REGION, _TIME)
    assert not np.isnan(fetched.values[0, 0]) and np.isnan(fetched.values[0, 1])


def test_cells_on_another_grid_are_refused():
    moved = xr.DataArray([[True, True]], dims=("y", "x"), coords={"y": [30.0], "x": [0.0, 1.0]})
    calculator = Calculator(lambda c: c.tavg.mean("month"), "mean")
    with pytest.raises(ValueError, match="same grid"):
        CellsOnlySource(_MonthlySource(), moved).compute(calculator, _REGION, _TIME)
    with pytest.raises(ValueError, match="same grid"):
        CellsOnlySource(_MonthlySource(), moved).fetch("t", _REGION, _TIME)


def test_the_provenance_is_the_sources():
    source = CellsOnlySource(_MonthlySource(), _kept(True, True))
    assert source.provenance() == "two cells of test climate"
    assert source.provenance_for(["t"]) == "test climate for t"
