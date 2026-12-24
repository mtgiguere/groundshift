import numpy as np
import pytest
import xarray as xr

from scripts.ingest.download_landsat import (
    _all_files_present,
    _annual_median,
    _compute_ndvi,
    _compute_trend,
    _expected_filename,
    download_landsat,
)


def _da(values) -> xr.DataArray:
    return xr.DataArray(np.array(values, dtype=float))


class TestExpectedFilename:
    def test_returns_string(self):
        assert isinstance(_expected_filename("ethiopia"), str)

    def test_contains_region(self):
        assert "ethiopia" in _expected_filename("ethiopia")

    def test_is_tif(self):
        assert _expected_filename("ethiopia").endswith(".tif")

    def test_differs_by_region(self):
        assert _expected_filename("ethiopia") != _expected_filename("colombia")


class TestAllFilesPresent:
    def test_returns_false_when_dir_empty(self, tmp_path):
        assert _all_files_present(tmp_path, "ethiopia") is False

    def test_returns_true_when_file_exists(self, tmp_path):
        (tmp_path / _expected_filename("ethiopia")).touch()
        assert _all_files_present(tmp_path, "ethiopia") is True


class TestComputeNdvi:
    def test_returns_dataarray(self):
        red = _da([[0.1, 0.2]])
        nir = _da([[0.4, 0.5]])
        result = _compute_ndvi(red, nir)
        assert isinstance(result, xr.DataArray)

    def test_formula_is_correct(self):
        # NDVI = (NIR - Red) / (NIR + Red)
        red = _da([[0.1]])
        nir = _da([[0.3]])
        result = _compute_ndvi(red, nir)
        expected = (0.3 - 0.1) / (0.3 + 0.1)
        assert float(result.values[0, 0]) == pytest.approx(expected)

    def test_values_in_range(self):
        red = _da([[0.05, 0.2], [0.15, 0.3]])
        nir = _da([[0.35, 0.1], [0.45, 0.25]])
        result = _compute_ndvi(red, nir)
        assert float(result.min()) >= -1.0
        assert float(result.max()) <= 1.0


class TestAnnualMedian:
    def test_returns_dataarray(self):
        time = xr.DataArray(np.array([2010, 2010, 2011], dtype=int), dims=["time"])
        ndvi = xr.DataArray(
            np.array([[[0.4]], [[0.5]], [[0.3]]]),
            dims=["time", "y", "x"],
            coords={"time": time},
        )
        result = _annual_median(ndvi)
        assert isinstance(result, xr.DataArray)

    def test_reduces_to_annual_values(self):
        time = xr.DataArray(np.array([2010, 2010, 2011], dtype=int), dims=["time"])
        ndvi = xr.DataArray(
            np.array([[[0.4]], [[0.6]], [[0.3]]]),
            dims=["time", "y", "x"],
            coords={"time": time},
        )
        result = _annual_median(ndvi)
        # 2010 median of [0.4, 0.6] = 0.5; 2011 = 0.3
        assert result.sizes["time"] == 2

    def test_median_is_correct(self):
        time = xr.DataArray(np.array([2010, 2010], dtype=int), dims=["time"])
        ndvi = xr.DataArray(
            np.array([[[0.4]], [[0.6]]]),
            dims=["time", "y", "x"],
            coords={"time": time},
        )
        result = _annual_median(ndvi)
        assert float(result.isel(time=0).values[0, 0]) == pytest.approx(0.5)


class TestComputeTrend:
    def test_returns_dataarray(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((2, 2), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        result = _compute_trend(ndvi)
        assert isinstance(result, xr.DataArray)

    def test_positive_trend_for_increasing_ndvi(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = _compute_trend(ndvi)
        assert float(slope.values[0, 0]) > 0

    def test_negative_trend_for_declining_ndvi(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.6 - i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = _compute_trend(ndvi)
        assert float(slope.values[0, 0]) < 0

    def test_slope_magnitude_is_correct(self):
        # Perfect linear increase of 0.01 NDVI/year
        years = np.array([2010, 2011, 2012, 2013, 2014])
        data = np.stack([np.full((1, 1), 0.4 + i * 0.01) for i in range(5)])
        ndvi = xr.DataArray(data, dims=["time", "y", "x"], coords={"time": years})
        slope = _compute_trend(ndvi)
        assert float(slope.values[0, 0]) == pytest.approx(0.01, abs=1e-6)


def _fake_catalog(monkeypatch):
    """pystac_client and stackstac stand-ins: the catalog finds one scene and
    stack() records how it was called, then stops the download there."""
    import sys
    import types

    class StopDownloadError(Exception):
        pass

    calls = {}

    def stack(items, **kwargs):
        calls.update(kwargs)
        raise StopDownloadError

    search = types.SimpleNamespace(items=lambda: [object()])
    catalog = types.SimpleNamespace(search=lambda **kwargs: search)
    monkeypatch.setitem(
        sys.modules,
        "pystac_client",
        types.SimpleNamespace(Client=types.SimpleNamespace(open=lambda url: catalog)),
    )
    monkeypatch.setitem(sys.modules, "stackstac", types.SimpleNamespace(stack=stack))
    return StopDownloadError, calls


class TestComputeTrendWithMissingYears:
    # The slope summed ndvi x (year - mean year) over all years: a year with no
    # clear scene counted as NDVI 0, and the years were centred on all of them.
    def test_a_missing_year_is_left_out_not_counted_as_zero(self):
        years = np.array([2010, 2011, 2012, 2013, 2014])
        values = np.array([0.40, np.nan, 0.42, 0.43, 0.44])
        ndvi = xr.DataArray(
            values.reshape(5, 1, 1), dims=["time", "y", "x"], coords={"time": years}
        )
        seen = np.isfinite(values)
        expected = np.polyfit(years[seen], values[seen], 1)[0]
        assert float(_compute_trend(ndvi).values[0, 0]) == pytest.approx(expected)

    def test_each_pixel_is_fitted_on_its_own_years(self):
        years = np.array([2010, 2011, 2012, 2013, 2014, 2015])
        a = np.array([0.30, 0.35, np.nan, 0.31, np.nan, 0.40])
        b = np.array([np.nan, 0.60, 0.58, 0.55, 0.57, np.nan])
        ndvi = xr.DataArray(
            np.stack([a, b], axis=1).reshape(6, 1, 2),
            dims=["time", "y", "x"],
            coords={"time": years},
        )
        slope = _compute_trend(ndvi).values[0]
        for got, values in zip(slope, (a, b), strict=True):
            seen = np.isfinite(values)
            assert got == pytest.approx(np.polyfit(years[seen], values[seen], 1)[0])

    def test_a_pixel_seen_in_fewer_than_two_years_has_no_trend(self):
        years = np.array([2010, 2011, 2012])
        values = np.array([np.nan, 0.5, np.nan])
        ndvi = xr.DataArray(
            values.reshape(3, 1, 1), dims=["time", "y", "x"], coords={"time": years}
        )
        assert np.isnan(_compute_trend(ndvi).values[0, 0])


def test_the_source_reads_the_file_the_download_writes(tmp_path):
    # The download wrote landsat_ndvi_trend_{region}.tif and the source read
    # landsat_ndvi_trend.tif, so a downloaded trend was never found.
    from groundshift.core.imagery.landsat_source import LandsatSource

    source = LandsatSource(tmp_path, "ethiopia")
    assert source.path("ndvi_trend") == tmp_path / _expected_filename("ethiopia")


def test_scenes_are_stacked_at_a_tenth_of_a_degree_as_reflectance(monkeypatch, tmp_path):
    # Earth Search's Landsat scenes are in UTM, so resolution=0.1 without an EPSG
    # code meant 0.1 m. Their red and nir08 bands carry scale 2.75e-05 and offset
    # -0.2 (raster:bands); an offset does not cancel in NDVI, so they are rescaled.
    stop, calls = _fake_catalog(monkeypatch)
    with pytest.raises(stop):
        download_landsat("ethiopia", dest_dir=tmp_path)
    assert calls["assets"] == ["red", "nir08"]
    assert (calls["epsg"], calls["resolution"], calls["rescale"]) == (4326, 0.1, True)
