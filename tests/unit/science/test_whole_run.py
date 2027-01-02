"""The `groundshift run` command end to end, with nothing mocked: describe, then
predict, then prescribe, from files on disk to the report and the GIS layers.

The other CLI tests put stand-ins where the phases are. Predict once failed on
every real crop profile, and Prescribe subtracted grids that did not line up,
while all of them passed (fixed in 6b8dcb1, December 2026). So this runs the shipped
coffee profile through the command itself.

The climate is the CRU TS 4.10 clip of Sidama, southern Ethiopia, and its ETOPO1
altitude (see conftest.py), written under the file names WorldClim's downloads
have. What the clip lacks is made up, and said here: sunshine and wind are one
value everywhere, "projections" are the same months made warmer by a known amount,
and GAEZ's loss tables lose nothing (tests/unit/conftest.py). So the numbers are
not results. What must hold is that the phases agree with each other.
"""

import json
import re

import numpy as np
import pytest
import rasterio
import rioxarray  # noqa: F401 - gives the grids .rio
import xarray as xr

import groundshift.cli as cli
from tests.unit.science.conftest import ELEVATION, FIXTURES

# °C added to every month, by scenario and the period's last year.
_WARMING = {
    ("ssp245", "2021-2040"): 1.0,
    ("ssp245", "2041-2060"): 1.5,
    ("ssp245", "2081-2100"): 2.0,
    ("ssp585", "2021-2040"): 1.0,
    ("ssp585", "2041-2060"): 2.5,
    ("ssp585", "2081-2100"): 4.0,
}
_PROJECTIONS = [f"{scenario}_{period}" for scenario, period in _WARMING]
_MODEL = "MIROC6"


def _write(path, grid: xr.DataArray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grid = grid.sortby("y", ascending=False).rio.write_crs("EPSG:4326")
    grid.astype("float32").rio.to_raster(path)


def _write_worldclim(root, place: str) -> None:
    """The place's clip as the files download_worldclim.py, _historical and _future
    leave under data/worldclim/."""
    with xr.open_dataset(FIXTURES / f"{place}.nc") as ds:
        months = {name: ds[name].load() for name in ("tmin", "tmax", "prec", "vapr")}
    with xr.open_dataset(ELEVATION / f"{place}.nc") as ds:
        elevation = ds["altitude_m"].load()
    months["srad"] = xr.full_like(months["tmin"], 20_000.0)  # kJ m-2 day-1
    months["wind"] = xr.full_like(months["tmin"], 2.0)  # m/s
    for name, grids in months.items():
        for month in range(1, 13):
            file = f"wc2.1_10m_{name}_{month:02d}.tif"
            _write(root / "10m" / file, grids.sel(month=month))
            if name in ("tmin", "tmax", "prec"):
                _write(root / "10m" / "1981-2000" / file, grids.sel(month=month))
    _write(root / "10m" / "wc2.1_10m_elev.tif", elevation)
    for (scenario, period), warmer in _WARMING.items():
        for name in ("tmin", "tmax", "prec"):
            grids = months[name] + (0.0 if name == "prec" else warmer)
            _write(root / "future" / f"wc2.1_10m_{name}_{_MODEL}_{scenario}_{period}.tif", grids)


@pytest.fixture(scope="module")
def runs(tmp_path_factory, _gaez_tables_lose_nothing):
    """Each phase's output folder, from one run of the command."""
    root = tmp_path_factory.mktemp("whole_run")
    _write_worldclim(root / "worldclim", "sidama")
    folders = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "_WORLDCLIM_DIR", root / "worldclim" / "10m")
        patch.setattr(cli, "_WORLDCLIM_FUTURE_DIR", root / "worldclim" / "future")
        for name in ("MONFREDA", "CONTEXT", "PLUGIN_DATA", "LANDSAT", "SENTINEL2"):
            patch.setattr(cli, f"_{name}_DIR", root / "not_downloaded")
        for phase in ("describe", "predict", "prescribe"):
            folders[phase] = root / phase
            command = f"groundshift run --crop coffee --region ethiopia --phase {phase} --out"
            models = [] if phase == "describe" else ["--gcm", _MODEL]
            patch.setattr("sys.argv", [*command.split(), str(folders[phase]), *models])
            cli.main()
    return folders


def _layer(folder, name: str) -> np.ndarray:
    with rasterio.open(folder / f"{name}.tif") as src:
        return src.read(1, masked=True).astype("float64").filled(np.nan)


def _report(folder) -> str:
    return (folder / "report.txt").read_text(encoding="utf-8")


def test_coffee_scores_somewhere_and_not_everywhere(runs):
    # The premise of the rest: an all-zero or all-one map would agree with anything.
    score = _layer(runs["describe"], "suitability")
    assert np.isfinite(score).sum() == 48  # the whole clip, 8 by 6
    assert np.nanmax(score) > 0.5
    assert np.nanmin(score) < 0.1


def test_describes_report_gives_its_maps_figures(runs):
    score = _layer(runs["describe"], "suitability")
    report = _report(runs["describe"])
    assert f"48 scored, {(score > 0).sum()} viable" in report
    assert f"mean={np.nanmean(score):.3f}" in report


def test_an_anchor_elsewhere_is_said_to_be_outside_and_raises_no_alert(runs):
    (huila,) = [line for line in _report(runs["describe"]).splitlines() if "Huila" in line]
    assert "n/a (outside region)" in huila
    assert "ALERT" not in huila


@pytest.mark.parametrize("projection", _PROJECTIONS)
def test_predicts_report_gives_its_maps_figures(runs, projection):
    score = _layer(runs["predict"], f"suitability_{projection}")
    line = next(
        line
        for line in _report(runs["predict"]).splitlines()
        if line.strip().startswith(f"[{projection.replace('_', ' / ')}]")
    )
    assert f"mean={np.nanmean(score):.3f}" in line
    assert f"viable={(score > 0).sum()} cells" in line


def test_more_warming_changes_the_score_more(runs):
    today = _layer(runs["describe"], "suitability")
    moved = {
        p: np.nanmean(abs(_layer(runs["predict"], f"suitability_{p}") - today))
        for p in _PROJECTIONS
    }
    assert 0 < moved["ssp245_2021-2040"] < moved["ssp245_2081-2100"] < moved["ssp585_2081-2100"]
    # The same warming under either scenario is the same climate.
    assert moved["ssp245_2021-2040"] == moved["ssp585_2021-2040"]


def test_prescribe_starts_from_describes_map(runs):
    np.testing.assert_array_equal(
        _layer(runs["prescribe"], "suitability_baseline"), _layer(runs["describe"], "suitability")
    )


@pytest.mark.parametrize("projection", _PROJECTIONS)
def test_change_is_predicts_map_less_describes_cell_by_cell(runs, projection):
    change = _layer(runs["prescribe"], f"change_{projection}")
    expected = _layer(runs["predict"], f"suitability_{projection}") - _layer(
        runs["describe"], "suitability"
    )
    assert np.isfinite(change).sum() == 48  # misaligned grids left few cells, or none
    np.testing.assert_allclose(change, expected, atol=1e-6)


@pytest.mark.parametrize("projection", _PROJECTIONS)
def test_zones_are_the_cells_the_cuts_pick(runs, projection):
    today = _layer(runs["describe"], "suitability")
    change = _layer(runs["prescribe"], f"change_{projection}")
    np.testing.assert_array_equal(
        _layer(runs["prescribe"], f"opportunity_{projection}") == 1, (today < 0.3) & (change > 0.1)
    )
    np.testing.assert_array_equal(
        _layer(runs["prescribe"], f"loss_{projection}") == 1, (today >= 0.3) & (change < -0.1)
    )


def test_every_other_crop_is_ranked_where_coffee_is_losing(runs):
    report = _report(runs["prescribe"])
    assert "not scored:" not in report.split("alternatives where")[1]
    ranked = re.findall(r"^ +\d\. (.+?)  ", report, re.MULTILINE)
    assert sorted(ranked) == ["Cacao", "Maize", "Olive", "Tea", "Wheat", "Wine Grape"]


@pytest.mark.parametrize("phase", ["describe", "predict", "prescribe"])
def test_every_layer_listed_is_there_and_no_other(runs, phase):
    listed = {
        layer["file"]
        for layer in json.loads((runs[phase] / "run.json").read_text(encoding="utf-8"))["layers"]
    }
    written = {p.name for p in runs[phase].iterdir()} - {"run.json", "report.txt"}
    assert listed == written
