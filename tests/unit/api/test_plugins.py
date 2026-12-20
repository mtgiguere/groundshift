"""Unit tests for GET /api/v1/plugins."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def plugin_data_dir(tmp_path):
    return tmp_path


@pytest.fixture
def client(plugin_data_dir):
    from groundshift.api.app import create_app

    return TestClient(create_app(plugin_data_dir=plugin_data_dir))


class TestPluginsList:
    def test_returns_200(self, client):
        assert client.get("/api/v1/plugins").status_code == 200

    def test_no_plugin_ships_today(self, plugin_data_dir, client):
        # Old data files of retired plugins do not list them as available.
        for name in ("frost_risk_min_temp_ssp245_2040.nc", "land_tenure_security.nc"):
            (plugin_data_dir / name).touch()
        assert client.get("/api/v1/plugins").json() == {"plugins": [], "total": 0}
