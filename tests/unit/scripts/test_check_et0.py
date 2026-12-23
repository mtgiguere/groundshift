"""The Hargreaves check: Hargreaves against the run's Penman-Monteith on WorldClim.

The equations are tested against FAO-56's worked examples in
tests/unit/core/envelope/test_et0.py; the figures on real data are rerun by
tests/integration/test_et0_check_real_data.py.
"""

from pathlib import Path

import pytest

from scripts import check_et0
from scripts.check_et0 import input_filenames, wind_height_m


def test_the_inputs_are_every_monthly_normal_and_elevation():
    names = input_filenames("10m")
    assert len(names) == 73
    for variable in ("tmin", "tmax", "prec", "srad", "wind", "vapr"):
        assert f"wc2.1_10m_{variable}_01.tif" in names
        assert f"wc2.1_10m_{variable}_12.tif" in names
    assert "wc2.1_10m_elev.tif" in names


def test_running_without_the_inputs_says_how_to_get_them(tmp_path: Path):
    with pytest.raises(SystemExit, match="download_worldclim.py"):
        check_et0.main(["ethiopia"], data_dir=tmp_path)


def test_the_wind_is_read_at_the_runs_height_unless_stated(tmp_path: Path):
    settings = tmp_path / "climate_variables.yaml"
    settings.write_text("et0:\n  method: penman_monteith\n  wind_height_m: 10\n")
    assert wind_height_m(None, settings) == 10.0
    assert wind_height_m(2.0, settings) == 2.0


def test_a_hargreaves_run_must_state_the_wind_height(tmp_path: Path):
    settings = tmp_path / "climate_variables.yaml"
    settings.write_text("et0:\n  method: hargreaves\n")
    with pytest.raises(SystemExit, match="--wind-height-m"):
        wind_height_m(None, settings)
    assert wind_height_m(10.0, settings) == 10.0
