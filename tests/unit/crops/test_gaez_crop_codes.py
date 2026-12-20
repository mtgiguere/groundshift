"""Each crop profile names its FAO GAEZ v5 crop code, or has none if GAEZ lacks the crop.

Codes are GAEZ v5's own (as in its file names). Checked against the
RES05-SXX listing in FAO's fao-gismgr-gaez-v5-data bucket, December 2026.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

PROFILES = Path(__file__).parents[3] / "crop_profiles"


@pytest.mark.parametrize(
    ("crop_id", "gaez_code"),
    [
        # GAEZ v5 has one coffee layer, "best type": the better of arabica and
        # robusta per cell. Our profiles are arabica, so expect disagreement in
        # hot lowlands where only robusta does well.
        ("coffee", "COF"),
        ("tea", "TEA"),
        ("cacao", "COC"),
        ("maize", "MZE"),
        ("wheat", "WHE"),
        ("olive", "OLV"),
    ],
)
def test_profile_names_its_gaez_crop_code(crop_id, gaez_code):
    profile = load_profile_from_yaml(PROFILES / f"{crop_id}.yaml")
    assert profile["gaez_crop_code"] == gaez_code


def test_wine_grape_has_no_gaez_code_because_gaez_v5_has_no_grape_layer():
    profile = load_profile_from_yaml(PROFILES / "wine_grape.yaml")
    assert "gaez_crop_code" not in profile


@pytest.mark.parametrize(
    ("crop_id", "climate_code"),
    [
        # GAEZ v5's agro-climatic module (RES02) names crops with 4 letters
        # (GAEZ v4 Table 4-3). It has arabica coffee on its own, which our
        # profile is; its suitability index has only the best of both types.
        ("coffee", "COFA"),
        ("tea", "TEAS"),
        ("cacao", "COCO"),
        ("maize", "MAIZ"),
        ("wheat", "WHEA"),
        ("olive", "OLIV"),
    ],
)
def test_profile_names_its_gaez_climate_code(crop_id, climate_code):
    profile = load_profile_from_yaml(PROFILES / f"{crop_id}.yaml")
    assert profile["gaez_climate_code"] == climate_code


def test_wine_grape_has_no_gaez_climate_code_either():
    assert "gaez_climate_code" not in load_profile_from_yaml(PROFILES / "wine_grape.yaml")
