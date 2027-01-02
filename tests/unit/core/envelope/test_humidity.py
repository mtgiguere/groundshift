"""Relative humidity for GAEZ's humidity limits (core/envelope/humidity.py).

FAO-56 (Allen et al. 1998): saturation vapour pressure e°(T) (Eq. 11, Annex 2
Table 2.3), the mean saturation vapour pressure of a day (Eq. 12), and actual
vapour pressure from mean relative humidity (Eq. 19), read the other way. GAEZ
v4 (FAO & IIASA 2021, Appendix 4-3): RHavg, "Average annual relative humidity";
RHmin, "Minimum mean monthly relative humidity".
"""

from pathlib import Path

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from groundshift.core.envelope.climate_source import UnsupportedVariableError
from groundshift.core.envelope.humidity import (
    HELD_VARIABLES,
    RH_ANNUAL,
    RH_LOWEST_MONTH,
    WorldClimHumiditySource,
    held_humidity,
    monthly_relative_humidity,
    saturation_vapour_pressure,
)
from groundshift.models.bounding_box import BoundingBox
from tests.unit.core.envelope.climate_factory import months_on_cell


def _months(values) -> xr.DataArray:
    return months_on_cell(values)


class TestSaturation:
    def test_saturation_vapour_pressure_is_fao56s(self):
        # FAO-56 Annex 2, Table 2.3: e°(25 °C) = 3.168 kPa, e°(18 °C) = 2.064 kPa.
        assert saturation_vapour_pressure(25.0) == pytest.approx(3.168, abs=5e-4)
        assert saturation_vapour_pressure(18.0) == pytest.approx(2.064, abs=5e-4)


class TestMonthlyRelativeHumidity:
    def test_vapour_pressure_over_the_mean_saturation_of_the_day(self):
        # FAO-56 Example 5: Tmin 18 °C, Tmax 25 °C and a mean RH of 68% give
        # ea = 0.68 (3.168 + 2.064) / 2 = 1.78 kPa (Eq. 19); read the other way.
        rh = monthly_relative_humidity(
            _months([1.779] * 12), _months([18] * 12), _months([25] * 12)
        )
        assert float(rh.isel(month=0).squeeze()) == pytest.approx(0.68, abs=1e-3)

    def test_the_mean_of_two_saturations_not_the_saturation_of_the_mean(self):
        # FAO-56: e° at the mean temperature underestimates es (Eq. 12's note),
        # so RH would run high.
        ea, tmin, tmax = 1.5, 15.0, 31.0
        rh = float(monthly_relative_humidity(
            _months([ea] * 12), _months([tmin] * 12), _months([tmax] * 12)
        ).isel(month=0).squeeze())  # fmt: skip
        es = (saturation_vapour_pressure(tmax) + saturation_vapour_pressure(tmin)) / 2
        assert rh == pytest.approx(ea / es)
        assert rh < ea / saturation_vapour_pressure((tmin + tmax) / 2)

    def test_a_month_above_saturation_is_taken_as_saturated(self):
        # Vapour pressure and temperature are interpolated apart: a month can
        # hold more vapour than its temperatures allow, which cannot be true.
        rh = monthly_relative_humidity(_months([5.0] * 12), _months([18] * 12), _months([25] * 12))
        assert float(rh.max()) == 1.0

    def test_a_missing_input_is_missing(self):
        vapr = [2.0] * 11 + [np.nan]
        rh = monthly_relative_humidity(_months(vapr), _months([18] * 12), _months([25] * 12))
        assert np.isnan(float(rh.isel(month=11).squeeze()))


class TestHeldVariables:
    _RH = [0.80, 0.82, 0.78, 0.75, 0.70, 0.65, 0.60, 0.55, 0.62, 0.70, 0.76, 0.79]

    def test_rhavg_is_the_mean_of_the_twelve_months(self):
        value = float(held_humidity(RH_ANNUAL, _months(self._RH)).squeeze())
        assert value == pytest.approx(np.mean(self._RH))

    def test_rhmin_is_the_lowest_monthly_mean(self):
        value = float(held_humidity(RH_LOWEST_MONTH, _months(self._RH)).squeeze())
        assert value == pytest.approx(0.55)

    def test_a_missing_month_makes_both_missing(self):
        rh = _months(self._RH[:11] + [np.nan])
        for variable in HELD_VARIABLES:
            assert np.isnan(float(held_humidity(variable, rh).squeeze()))

    def test_the_variables_are_fractions_named_for_their_unit(self):
        assert all(v.endswith("_fraction") for v in HELD_VARIABLES)

    def test_an_unknown_variable_is_refused(self):
        with pytest.raises(UnsupportedVariableError, match="relative_humidity_fraction"):
            held_humidity("dew_point_c", _months(self._RH))


REGION = BoundingBox(min_lon=35.0, min_lat=3.0, max_lon=42.0, max_lat=15.0)


def _write_tif(path: Path, value: float) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", height=150, width=120, count=1, dtype="float32",
        crs=CRS.from_epsg(4326), transform=from_bounds(30.0, -5.0, 50.0, 20.0, 120, 150),
        nodata=-3.4e38,
    ) as dst:  # fmt: skip
        dst.write(np.full((1, 150, 120), value, dtype="float32"))


@pytest.fixture
def normals_dir(tmp_path: Path) -> Path:
    for month in range(1, 13):
        _write_tif(tmp_path / f"wc2.1_10m_tmin_{month:02d}.tif", 18.0)
        _write_tif(tmp_path / f"wc2.1_10m_tmax_{month:02d}.tif", 25.0)
        _write_tif(tmp_path / f"wc2.1_10m_vapr_{month:02d}.tif", 1.779 if month != 7 else 1.0)
    return tmp_path


class TestWorldClimHumiditySource:
    def test_serves_rhavg_and_rhmin_from_the_normals(self, normals_dir):
        source = WorldClimHumiditySource(normals_dir)
        rhavg = source.fetch(RH_ANNUAL, REGION, None)
        rhmin = source.fetch(RH_LOWEST_MONTH, REGION, None)
        july = 1.0 / ((3.168 + 2.064) / 2)
        assert float(rhmin.mean()) == pytest.approx(july, abs=1e-3)
        assert float(rhavg.mean()) == pytest.approx((11 * 0.68 + july) / 12, abs=1e-3)
        assert float(rhavg.x.min()) >= REGION.min_lon

    def test_reads_the_normals_once_per_region(self, normals_dir, monkeypatch):
        source = WorldClimHumiditySource(normals_dir)
        reads = []
        original = source._normals.read
        monkeypatch.setattr(source._normals, "read", lambda *a: reads.append(a) or original(*a))
        source.fetch(RH_ANNUAL, REGION, None)
        source.fetch(RH_LOWEST_MONTH, REGION, None)
        assert len(reads) == 3

    def test_threads_asking_at_once_read_the_normals_once(self, normals_dir, monkeypatch):
        import time
        from concurrent.futures import ThreadPoolExecutor

        source = WorldClimHumiditySource(normals_dir)
        reads = []
        original = source._normals.read

        def slow(*a):
            time.sleep(0.1)
            reads.append(a)
            return original(*a)

        monkeypatch.setattr(source._normals, "read", slow)
        with ThreadPoolExecutor(4) as pool:
            asked = [pool.submit(source.fetch, RH_ANNUAL, REGION, None) for _ in range(4)]
        for one in asked:
            one.result()  # raises what its thread raised
        assert len(reads) == 3

    def test_refuses_any_other_variable(self, normals_dir):
        with pytest.raises(UnsupportedVariableError, match="relative_humidity"):
            WorldClimHumiditySource(normals_dir).fetch("mean_annual_temp_c", REGION, None)

    def test_missing_vapour_pressure_names_the_download_script(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="download_worldclim.py"):
            WorldClimHumiditySource(tmp_path).fetch(RH_ANNUAL, REGION, None)

    def test_provenance_says_the_normals_are_held_for_every_period(self, tmp_path):
        text = WorldClimHumiditySource(tmp_path).provenance()
        assert "WorldClim 2.1" in text
        assert "1970-2000" in text
        assert "FAO-56" in text
        assert "held for every period" in text
