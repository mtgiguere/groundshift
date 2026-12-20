"""Verify that real crop profiles activate the expected plugins."""

from pathlib import Path

import pytest
import yaml

from groundshift.plugins.cooperative_infra import CooperativeInfraPlugin
from groundshift.plugins.land_tenure import LandTenurePlugin

_PROFILES_DIR = Path(__file__).parents[3] / "crop_profiles"
_PROFILE_IDS = [p.stem for p in sorted(_PROFILES_DIR.glob("*.yaml"))]


@pytest.fixture(params=_PROFILE_IDS)
def profile(request):
    path = _PROFILES_DIR / f"{request.param}.yaml"
    return yaml.safe_load(path.read_text())


@pytest.mark.parametrize("plugin_cls", [CooperativeInfraPlugin, LandTenurePlugin])
def test_context_plugins_accept_every_profile(profile, tmp_path, plugin_cls):
    assert plugin_cls(tmp_path).validate_config(profile) is True
