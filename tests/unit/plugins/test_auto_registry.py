"""Unit tests for build_plugin_registry — auto-detection from plugin data files."""

import pytest

from groundshift.plugins.auto_registry import build_plugin_registry


def test_an_empty_folder_registers_nothing(tmp_path):
    assert build_plugin_registry(tmp_path).list_plugins() == []


@pytest.mark.parametrize(
    "filename",
    [
        "frost_risk_min_temp_ssp245_2040.nc",
        "drought_stress_precip_ssp245_2040.nc",
        "heat_stress_mean_temp_ssp245_2040.nc",
        "groundwater_tws_baseline.nc",
        "pest_disease_clr_ssp245_2040.nc",
        "phenology_gdd_ssp245_2040.nc",
        "cooperative_infra_access.nc",
        "land_tenure_security.nc",
    ],
)
def test_files_of_retired_plugins_register_nothing(tmp_path, filename):
    # Retired December 2026 (docs/PLUGIN.md, "Retired plugins"): old data files
    # left in data/plugin_data must not bring them back. Land tenure is now
    # prescribe context (groundshift/core/context), read from its own file.
    (tmp_path / filename).touch()
    assert build_plugin_registry(tmp_path).list_plugins() == []
