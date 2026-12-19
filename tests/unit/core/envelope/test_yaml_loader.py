"""Crop profiles are UTF-8: citations carry names and units like "Alègre" and "°C"."""

from pathlib import Path

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

CITATION = "Optimum 18-21 °C: Alègre (1959) — via DaMatta et al."


def test_profile_text_is_read_as_utf8_whatever_the_platform_default(tmp_path: Path):
    # Windows defaults to cp1252, which turned "°C" into "Â°C" and "—" into "â€”".
    path = tmp_path / "crop.yaml"
    path.write_text(f"crop_id: crop\nthreshold_sources:\n  t: '{CITATION}'\n", encoding="utf-8")
    assert load_profile_from_yaml(path)["threshold_sources"]["t"] == CITATION
