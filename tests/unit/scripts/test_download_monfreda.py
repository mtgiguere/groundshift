"""
Unit tests for the Monfreda crop-map ingest script's pure functions.

The download itself (I/O boundary) is not tested here.
"""

from pathlib import Path

from scripts.ingest.download_monfreda import (
    USE_AGREEMENT,
    _archive_url,
    _crops,
    _missing_files,
)


def _write_profile(directory: Path, crop_id: str, monfreda_crop: str | None) -> None:
    lines = [f"crop_id: {crop_id}"]
    if monfreda_crop:
        lines.append(f"monfreda_crop: {monfreda_crop}")
    (directory / f"{crop_id}.yaml").write_text("\n".join(lines) + "\n")


def test_crops_are_the_profiles_monfreda_names_unique_and_sorted(tmp_path):
    _write_profile(tmp_path, "wine_grape", "grape")
    _write_profile(tmp_path, "cacao", "cocoa")
    _write_profile(tmp_path, "table_grape", "grape")
    _write_profile(tmp_path, "teff", None)
    assert _crops(tmp_path) == ["cocoa", "grape"]


def test_archives_come_over_https_from_uc_davis():
    # The same host as WorldClim; earthstat.org itself serves only plain http.
    assert _archive_url("HarvestedAreaHectares") == (
        "https://geodata.ucdavis.edu/geodata/crops/monfreda/Monfreda_HarvestedAreaHectares.zip"
    )


def test_missing_files_are_both_layers_of_each_crop_not_on_disk(tmp_path):
    (tmp_path / "grape_HarvestedAreaHectares.tif").write_bytes(b"")
    assert _missing_files(tmp_path, ["grape", "olive"]) == [
        "grape_DataQuality_HarvestedArea.tif",
        "olive_HarvestedAreaHectares.tif",
        "olive_DataQuality_HarvestedArea.tif",
    ]


def test_the_use_agreement_is_quoted_so_every_user_sees_it():
    assert "Re-release of the data" in USE_AGREEMENT
    assert "explicit permission" in USE_AGREEMENT
