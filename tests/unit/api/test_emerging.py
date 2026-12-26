import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from groundshift.api.app import create_app

    results_dir = tmp_path_factory.mktemp("emerging")
    coffee_data = {
        "crop_id": "coffee",
        "region": "ethiopia",
        "climate": {
            "dataset": "WorldClim 2.1 CMIP6 downscaled projections",
            "models": ["MRI-ESM2-0", "MIROC6"],
        },
        "zones": [
            {
                "scenario": "ssp245",
                "horizon_year": 2040,
                "period": "2021-2040",
                "cell_count": 87,
                "confidence": "low",
            },
            {
                "scenario": "ssp585",
                "horizon_year": 2100,
                "period": "2081-2100",
                "cell_count": 38,
                "confidence": "low",
            },
        ],
    }
    (results_dir / "coffee_ethiopia.json").write_text(json.dumps(coffee_data))
    return TestClient(create_app(results_dir=results_dir))


class TestEmergingEndpoint:
    def test_known_crop_with_results_returns_200(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        assert r.status_code == 200

    def test_unknown_crop_returns_404(self, client):
        r = client.get("/api/v1/crops/no_such_crop_xyz/emerging")
        assert r.status_code == 404

    def test_response_has_crop_id(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        assert r.json()["crop_id"] == "coffee"

    def test_response_has_emerging_zones_list(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        assert isinstance(r.json()["emerging_zones"], list)

    def test_zones_include_scenario_and_horizon(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        zone = r.json()["emerging_zones"][0]
        assert "scenario" in zone
        assert "horizon_year" in zone

    def test_each_zone_names_its_period_and_the_climate_data_and_models(self, client):
        # Zones are pooled from several result files, which may have been run
        # with different models, so provenance travels with each zone.
        r = client.get("/api/v1/crops/coffee/emerging")
        zone = r.json()["emerging_zones"][0]
        assert zone["period"] == "2021-2040"
        assert zone["climate_dataset"] == "WorldClim 2.1 CMIP6 downscaled projections"
        assert zone["climate_models"] == ["MRI-ESM2-0", "MIROC6"]

    def test_zones_include_cell_count_and_confidence(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        zone = r.json()["emerging_zones"][0]
        assert "cell_count" in zone
        assert "confidence" in zone

    def test_zones_include_region(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        zone = r.json()["emerging_zones"][0]
        assert "region" in zone
        assert zone["region"] == "ethiopia"

    def test_cell_count_is_integer(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        assert isinstance(r.json()["emerging_zones"][0]["cell_count"], int)

    def test_correct_zone_count_from_file(self, client):
        r = client.get("/api/v1/crops/coffee/emerging")
        assert len(r.json()["emerging_zones"]) == 2

    def test_region_filter_returns_matching_zones(self, client):
        r = client.get("/api/v1/crops/coffee/emerging?region=ethiopia")
        assert r.status_code == 200
        for zone in r.json()["emerging_zones"]:
            assert zone["region"] == "ethiopia"

    def test_region_filter_unknown_region_returns_404(self, client):
        r = client.get("/api/v1/crops/coffee/emerging?region=no_such_region")
        assert r.status_code == 404


class TestWhatTheFilesRecord:
    """Each zone carries the baseline, water regime and caveats of its file, as it
    carries the climate data and models: zones are pooled from files that may
    differ. They were dropped before."""

    @pytest.fixture(scope="class")
    def zones(self, tmp_path_factory):
        from groundshift.api.app import create_app

        results_dir = tmp_path_factory.mktemp("emerging_recorded")
        zone = {
            "scenario": "ssp585",
            "horizon_year": 2100,
            "period": "2081-2100",
            "cell_count": 12,
            "confidence": "low",
        }
        climate = {"dataset": "WorldClim 2.1 CMIP6", "models": ["MIROC6"]}
        recorded = {
            "crop_id": "wine_grape",
            "region": "ethiopia",
            "baseline": "WorldClim 2.1, 1970-2000 normals",
            "water": "rain-fed",
            "caveats": ["growing_season_temp_c has no citation"],
            "trend_rule": "significance",
            "trend_alpha": 0.05,
            "climate": climate,
            "zones": [{**zone, "trend": {"slope": -0.0005, "floor": 0.0004, "p": 0.31}}],
        }
        older = {"crop_id": "wine_grape", "region": "colombia", "climate": climate}
        older["zones"] = [zone]
        (results_dir / "wine_grape_ethiopia.json").write_text(json.dumps(recorded))
        (results_dir / "wine_grape_colombia.json").write_text(json.dumps(older))
        client = TestClient(create_app(results_dir=results_dir))
        wine = client.get("/api/v1/crops/wine/emerging")
        body = client.get("/api/v1/crops/wine_grape/emerging").json()
        return {z["region"]: z for z in body["emerging_zones"]} | {"wine": wine}

    def test_a_zone_carries_its_files_baseline_water_and_caveats(self, zones):
        zone = zones["ethiopia"]
        assert zone["baseline"] == "WorldClim 2.1, 1970-2000 normals"
        assert zone["water"] == "rain-fed"
        assert zone["caveats"] == ["growing_season_temp_c has no citation"]

    def test_a_file_from_before_they_were_recorded_says_so(self, zones):
        zone = zones["colombia"]
        rerun = "not recorded: re-run scripts/export_emerging.py"
        assert rerun in zone["baseline"] and rerun in zone["water"]
        assert len(zone["caveats"]) == 1 and rerun in zone["caveats"][0]
        assert rerun in zone["trend_rule"] and zone["trend"] is None

    def test_a_zone_carries_the_trend_rule_and_what_its_cells_showed(self, zones):
        zone = zones["ethiopia"]
        assert zone["trend_rule"] == "significance, alpha 0.05"
        assert zone["trend"] == {"slope": -0.0005, "floor": 0.0004, "p": 0.31}

    def test_a_crop_is_not_served_another_crops_files(self, zones):
        # wine_*.json matches wine_grape_ethiopia.json; the file says whose it is.
        assert zones["wine"].status_code == 404
