"""The calculator settings file: how derived variables are computed, one file per run.

Every crop in a run is scored on the same definitions, so crops stay
comparable; the definitions are printed with the output so two runs with
different settings can't be mistaken for each other.
"""

import numpy as np
import pytest
import xarray as xr

from groundshift.core.envelope.calculators import DEFAULT_SETTINGS_PATH, load_calculators
from groundshift.core.envelope.monthly import BIOCLIM, MonthlyClimate
from groundshift.core.envelope.water_balance import dry_months


def _write(tmp_path, text: str):
    path = tmp_path / "climate_variables.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _climate() -> MonthlyClimate:
    def cell(values):
        return xr.DataArray(
            np.array(values, dtype="float64").reshape(12, 1, 1),
            dims=("month", "y", "x"),
            coords={"month": np.arange(1, 13), "y": [7.0], "x": [38.0]},
        )

    return MonthlyClimate(
        tmin=cell([12] * 12),
        tmax=cell([26] * 12),
        prec=cell([0, 5, 30, 60, 50, 80, 150, 160, 90, 40, 10, 0]),
    )


def test_the_shipped_settings_load_and_keep_every_bioclim_variable():
    calculators = load_calculators(DEFAULT_SETTINGS_PATH)
    assert BIOCLIM.keys() <= calculators.keys()
    assert "dry_months" in calculators


def test_the_shipped_settings_use_fao_half_et0():
    calculators = load_calculators(DEFAULT_SETTINGS_PATH)
    climate = _climate()
    expected = dry_months(climate, fraction=0.5)
    assert float(calculators["dry_months"].compute(climate).squeeze()) == float(expected.squeeze())


def test_the_fraction_comes_from_the_file(tmp_path):
    path = _write(tmp_path, "dry_months:\n  et0: hargreaves\n  fraction: 0.3\n")
    climate = _climate()
    got = load_calculators(path)["dry_months"].compute(climate)
    assert float(got.squeeze()) == float(dry_months(climate, fraction=0.3).squeeze())


def test_the_definition_states_the_rule_and_its_sources(tmp_path):
    path = _write(tmp_path, "dry_months:\n  et0: hargreaves\n  fraction: 0.3\n")
    definition = load_calculators(path)["dry_months"].definition
    assert "0.3" in definition
    assert "Hargreaves" in definition
    assert "FAO-56" in definition


def test_an_unknown_et0_method_is_refused(tmp_path):
    path = _write(tmp_path, "dry_months:\n  et0: thornthwaite\n  fraction: 0.5\n")
    with pytest.raises(ValueError, match="hargreaves"):
        load_calculators(path)


@pytest.mark.parametrize("fraction", [0, -0.5, "half"])
def test_the_fraction_must_be_a_positive_number(tmp_path, fraction):
    path = _write(tmp_path, f"dry_months:\n  et0: hargreaves\n  fraction: {fraction}\n")
    with pytest.raises(ValueError, match="fraction"):
        load_calculators(path)


def test_a_missing_setting_is_refused_rather_than_defaulted(tmp_path):
    path = _write(tmp_path, "dry_months:\n  et0: hargreaves\n")
    with pytest.raises(ValueError, match="fraction"):
        load_calculators(path)


def test_an_unknown_variable_is_refused(tmp_path):
    path = _write(tmp_path, "wet_months:\n  fraction: 1.0\n")
    with pytest.raises(ValueError, match="wet_months"):
        load_calculators(path)


def test_a_bioclim_definition_cannot_be_overridden(tmp_path):
    # Bioclim variables reproduce WorldClim's published layers; they are not settings.
    path = _write(tmp_path, "mean_annual_temp_c:\n  method: median\n")
    with pytest.raises(ValueError, match="mean_annual_temp_c"):
        load_calculators(path)


def test_the_fao_threshold_is_cited_when_used_and_not_claimed_otherwise(tmp_path):
    fao = load_calculators(DEFAULT_SETTINGS_PATH)["dry_months"].definition
    assert "Soils Bulletin 73" in fao
    path = _write(tmp_path, "dry_months:\n  et0: hargreaves\n  fraction: 0.3\n")
    assert "Soils Bulletin 73" not in load_calculators(path)["dry_months"].definition


def test_the_hargreaves_caveat_reports_the_penman_monteith_check():
    # Measured, not only FAO-56's general warning. The figures come from the
    # check script; tests/integration/test_et0_check_real_data.py reruns it.
    caveat = load_calculators()["dry_months"].caveat
    assert "FAO-56 Penman-Monteith" in caveat
    assert "python -m scripts.check_et0" in caveat
    assert "1970-2000" in caveat
