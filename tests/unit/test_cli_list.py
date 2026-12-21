"""groundshift list: the choices a run accepts, read from the same places a
run reads them, so a GIS plugin (or a person) never keeps its own copy."""

import json
import sys

from groundshift.cli import DEFAULT_BASELINE, main
from groundshift.core.envelope.worldclim_future_source import DEFAULT_GCMS


def _list(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["groundshift", "list", *argv])
    main()
    return capsys.readouterr().out


class TestJson:
    def test_crops_are_the_profiles_a_run_reads(self, monkeypatch, capsys):
        choices = json.loads(_list(monkeypatch, capsys, "--json"))
        assert {"id": "coffee", "name": "Coffee (Arabica)"} in choices["crops"]
        assert [c["id"] for c in choices["crops"]] == [
            "cacao",
            "coffee",
            "maize",
            "olive",
            "tea",
            "wheat",
            "wine_grape",
        ]

    def test_a_new_profile_is_listed_without_touching_the_list(self, monkeypatch, capsys, tmp_path):
        (tmp_path / "sorghum.yaml").write_text("crop_id: sorghum\nname: Sorghum\n", "utf-8")
        monkeypatch.setattr("groundshift.cli._PROFILES_DIR", tmp_path)
        choices = json.loads(_list(monkeypatch, capsys, "--json"))
        assert choices["crops"] == [{"id": "sorghum", "name": "Sorghum"}]

    def test_regions_name_their_countries(self, monkeypatch, capsys):
        choices = json.loads(_list(monkeypatch, capsys, "--json"))
        assert choices["regions"][0] == {"id": "ethiopia", "countries": ["Ethiopia"]}
        assert [r["id"] for r in choices["regions"]] == ["ethiopia", "colombia", "central_america"]

    def test_the_run_options_and_their_defaults(self, monkeypatch, capsys):
        choices = json.loads(_list(monkeypatch, capsys, "--json"))
        assert choices["phases"] == ["describe", "predict", "prescribe"]
        assert choices["water"] == ["rainfed", "irrigated"]
        assert choices["rainfall"] == ["balance", "annual"]
        assert choices["inputs"] == ["low", "intermediate", "high"]
        assert choices["default_baseline"] == DEFAULT_BASELINE
        assert choices["default_gcms"] == list(DEFAULT_GCMS)


class TestText:
    def test_people_get_a_readable_list(self, monkeypatch, capsys):
        out = _list(monkeypatch, capsys)
        assert "crops:\n" in out and "  coffee      Coffee (Arabica)\n" in out
        assert "regions:\n" in out
        assert "  central_america  Belize, Guatemala, Honduras, El Salvador," in out
