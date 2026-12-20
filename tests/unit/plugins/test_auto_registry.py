"""Unit tests for build_plugin_registry — auto-detection from plugin data files."""

import pytest

from groundshift.plugins.auto_registry import build_plugin_registry
from groundshift.plugins.cooperative_infra import CooperativeInfraPlugin
from groundshift.plugins.land_tenure import LandTenurePlugin


def _ids(registry) -> list[str]:
    return [p.metadata.plugin_id for p in registry.list_plugins()]


def test_an_empty_folder_registers_nothing(tmp_path):
    assert build_plugin_registry(tmp_path).list_plugins() == []


@pytest.mark.parametrize(
    ("filename", "plugin_id", "plugin_cls"),
    [
        ("cooperative_infra_access.nc", "cooperative_infra", CooperativeInfraPlugin),
        ("land_tenure_security.nc", "land_tenure", LandTenurePlugin),
    ],
)
def test_a_plugin_is_registered_when_its_file_is_present(tmp_path, filename, plugin_id, plugin_cls):
    (tmp_path / filename).touch()
    registry = build_plugin_registry(tmp_path)
    assert _ids(registry) == [plugin_id]
    assert isinstance(registry.get(plugin_id), plugin_cls)


@pytest.mark.parametrize(
    "filename",
    [
        "frost_risk_min_temp_ssp245_2040.nc",
        "drought_stress_precip_ssp245_2040.nc",
        "heat_stress_mean_temp_ssp245_2040.nc",
        "groundwater_tws_baseline.nc",
        "pest_disease_clr_ssp245_2040.nc",
        "phenology_gdd_ssp245_2040.nc",
    ],
)
def test_files_of_retired_plugins_register_nothing(tmp_path, filename):
    # Retired December 2026 (docs/PLUGIN.md, "Retired plugins"): old data files
    # left in data/plugin_data must not bring them back.
    (tmp_path / filename).touch()
    assert build_plugin_registry(tmp_path).list_plugins() == []
