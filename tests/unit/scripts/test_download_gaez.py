"""
Unit tests for the GAEZ v5 ingest script's pure functions.

The download itself (I/O boundary) is not tested here. Only the pure helpers are.
"""

from pathlib import Path

from scripts.ingest.download_gaez import _crop_codes, _download_url, _missing_files

BASELINE_COFFEE = "GAEZ-V5.RES05-SXX.HP8100.AGERA5.HIST.COF.LRLM.tif"


def _write_profile(directory: Path, crop_id: str, gaez_code: str | None) -> None:
    lines = [f"crop_id: {crop_id}"]
    if gaez_code:
        lines.append(f"gaez_crop_code: {gaez_code}")
    (directory / f"{crop_id}.yaml").write_text("\n".join(lines) + "\n")


class TestCropCodes:
    def test_no_profiles_gives_no_codes(self, tmp_path):
        assert _crop_codes(tmp_path) == []

    def test_profiles_without_a_gaez_code_are_skipped(self, tmp_path):
        _write_profile(tmp_path, "wine_grape", None)
        assert _crop_codes(tmp_path) == []

    def test_codes_are_unique_and_sorted(self, tmp_path):
        # coffee and coffee_arabica both map to COF: download it once.
        _write_profile(tmp_path, "tea", "TEA")
        _write_profile(tmp_path, "coffee", "COF")
        _write_profile(tmp_path, "coffee_arabica", "COF")
        assert _crop_codes(tmp_path) == ["COF", "TEA"]

    def test_the_real_profiles_cover_the_six_gaez_crops(self):
        profiles = Path(__file__).parents[3] / "crop_profiles"
        assert _crop_codes(profiles) == ["COC", "COF", "MZE", "OLV", "TEA", "WHE"]


class TestDownloadUrl:
    def test_points_at_faos_public_bucket_5_arcmin_mapset(self):
        assert _download_url(BASELINE_COFFEE) == (
            "https://storage.googleapis.com/fao-gismgr-gaez-v5-data/"
            "DATA/GAEZ-V5/MAPSET/RES05-SXX/" + BASELINE_COFFEE
        )


class TestMissingFiles:
    def test_all_missing_in_an_empty_directory(self, tmp_path):
        assert _missing_files(tmp_path, ["COF", "TEA"]) == [
            BASELINE_COFFEE,
            "GAEZ-V5.RES05-SXX.HP8100.AGERA5.HIST.TEA.LRLM.tif",
        ]

    def test_files_already_present_are_not_listed(self, tmp_path):
        (tmp_path / BASELINE_COFFEE).touch()
        assert _missing_files(tmp_path, ["COF"]) == []

    def test_no_codes_means_nothing_missing(self, tmp_path):
        assert _missing_files(tmp_path, []) == []


class TestClimateOnlyLayer:
    """GAEZ's climate-only layer (RES02-FC0) is fetched beside the suitability index."""

    def test_the_real_profiles_name_six_climate_codes(self):
        profiles = Path(__file__).parents[3] / "crop_profiles"
        assert _crop_codes(profiles, key="gaez_climate_code") == [
            "COCO", "COFA", "MAIZ", "OLIV", "TEAS", "WHEA",
        ]  # fmt: skip

    def test_each_file_is_fetched_from_its_own_mapset(self):
        name = "GAEZ-V5.RES02-FC0.HP8100.AGERA5.HIST.WHEA.LRLM.tif"
        assert _download_url(name) == (
            "https://storage.googleapis.com/fao-gismgr-gaez-v5-data/"
            "DATA/GAEZ-V5/MAPSET/RES02-FC0/" + name
        )

    def test_both_layers_are_listed_as_missing(self, tmp_path):
        assert _missing_files(tmp_path, ["COF"], climate_codes=["COFA"]) == [
            BASELINE_COFFEE,
            "GAEZ-V5.RES02-FC0.HP8100.AGERA5.HIST.COFA.LRLM.tif",
        ]
