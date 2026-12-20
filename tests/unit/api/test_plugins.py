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


_KNOWN = {
    "cooperative_infra": "cooperative_infra_access.nc",
    "land_tenure": "land_tenure_security.nc",
}


class TestPluginsList:
    def test_returns_200(self, client):
        assert client.get("/api/v1/plugins").status_code == 200

    def test_lists_the_known_plugins(self, client):
        data = client.get("/api/v1/plugins").json()
        assert sorted(p["plugin_id"] for p in data["plugins"]) == sorted(_KNOWN)
        assert data["total"] == len(_KNOWN)

    def test_each_plugin_has_required_fields(self, client):
        for plugin in client.get("/api/v1/plugins").json()["plugins"]:
            for field in ("plugin_id", "name", "description", "threat_tier", "version", "status"):
                assert field in plugin

    def test_status_unavailable_when_no_data(self, client):
        statuses = {p["status"] for p in client.get("/api/v1/plugins").json()["plugins"]}
        assert statuses == {"unavailable"}

    @pytest.mark.parametrize("plugin_id", sorted(_KNOWN))
    def test_a_plugin_is_available_when_its_file_is_present(self, tmp_path, plugin_id):
        from groundshift.api.app import create_app

        (tmp_path / _KNOWN[plugin_id]).touch()
        c = TestClient(create_app(plugin_data_dir=tmp_path))
        statuses = {p["plugin_id"]: p["status"] for p in c.get("/api/v1/plugins").json()["plugins"]}
        assert statuses[plugin_id] == "available"
        assert [k for k, v in statuses.items() if v == "available"] == [plugin_id]
