import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from groundshift.api.app import create_app

    return TestClient(create_app())


class TestCropsList:
    def test_returns_200(self, client):
        r = client.get("/api/v1/crops")
        assert r.status_code == 200

    def test_response_has_crops_key(self, client):
        r = client.get("/api/v1/crops")
        assert "crops" in r.json()

    def test_crops_is_list(self, client):
        r = client.get("/api/v1/crops")
        assert isinstance(r.json()["crops"], list)

    def test_each_crop_has_id_and_name(self, client):
        r = client.get("/api/v1/crops")
        for crop in r.json()["crops"]:
            assert "id" in crop
            assert "name" in crop

    def test_total_matches_list_length(self, client):
        r = client.get("/api/v1/crops")
        data = r.json()
        assert data["total"] == len(data["crops"])

    def test_coffee_is_in_list(self, client):
        r = client.get("/api/v1/crops")
        ids = [c["id"] for c in r.json()["crops"]]
        assert "coffee" in ids


class TestCropDetail:
    def test_known_crop_returns_200(self, client):
        r = client.get("/api/v1/crops/coffee")
        assert r.status_code == 200

    def test_unknown_crop_returns_404(self, client):
        r = client.get("/api/v1/crops/no_such_crop_xyz")
        assert r.status_code == 404

    def test_response_id_matches_path(self, client):
        r = client.get("/api/v1/crops/coffee")
        assert r.json()["id"] == "coffee"

    def test_response_has_name(self, client):
        r = client.get("/api/v1/crops/coffee")
        assert "name" in r.json()

    def test_response_has_climate_envelope(self, client):
        r = client.get("/api/v1/crops/coffee")
        assert "climate_envelope" in r.json()

    def test_climate_envelope_has_thresholds(self, client):
        r = client.get("/api/v1/crops/coffee")
        envelope = r.json()["climate_envelope"]
        assert "thresholds" in envelope

    def test_temperature_threshold_has_four_bounds(self, client):
        r = client.get("/api/v1/crops/coffee")
        temp = r.json()["climate_envelope"]["thresholds"]["mean_annual_temp_c"]
        for key in ("viable_min", "optimal_min", "optimal_max", "viable_max"):
            assert key in temp


class TestOneSidedThreshold:
    def test_unbounded_side_is_null(self, tmp_path):
        # JSON has no infinity. A bound a profile leaves open (-.inf in YAML)
        # is reported as null, which the schema allows.
        from fastapi import FastAPI

        from groundshift.api.routes.crops import make_crops_router

        (tmp_path / "heat.yaml").write_text(
            "crop_id: heat\n"
            "name: Heat\n"
            "climate_envelope:\n"
            "  thresholds:\n"
            "    warmest_month_max_temp_c:\n"
            "      viable_min: -.inf\n"
            "      optimal_min: -.inf\n"
            "      optimal_max: 30.0\n"
            "      viable_max: 35.0\n"
        )
        app = FastAPI()
        app.include_router(make_crops_router(tmp_path))
        r = TestClient(app).get("/crops/heat")
        assert r.status_code == 200
        heat = r.json()["climate_envelope"]["thresholds"]["warmest_month_max_temp_c"]
        assert heat == {
            "viable_min": None,
            "optimal_min": None,
            "optimal_max": 30.0,
            "viable_max": 35.0,
        }
        schema = app.openapi()["components"]["schemas"]["ClimateThreshold"]
        assert {"type": "null"} in schema["properties"]["viable_min"]["anyOf"]


class TestProfileEncoding:
    def test_crop_name_is_read_as_utf8(self, tmp_path):
        from fastapi import FastAPI

        from groundshift.api.routes.crops import make_crops_router

        (tmp_path / "cafe.yaml").write_text(
            "crop_id: cafe\nname: Café — Arábica\nclimate_envelope:\n  thresholds: {}\n",
            encoding="utf-8",
        )
        app = FastAPI()
        app.include_router(make_crops_router(tmp_path))
        assert TestClient(app).get("/crops/cafe").json()["name"] == "Café — Arábica"
