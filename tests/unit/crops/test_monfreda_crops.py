"""Each crop profile names its crop in Monfreda et al. (2008), the crop map that
calibration anchors are judged on.

Names are Monfreda's own file-name stems, checked against the 173 members of
Monfreda_HarvestedAreaHectares.zip (geodata.ucdavis.edu), December 2026.
Monfreda's coffee is all coffee, arabica and robusta together (FAO's "coffee,
green"); the coffee profile is arabica.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

PROFILES = Path(__file__).parents[3] / "crop_profiles"


@pytest.mark.parametrize(
    ("crop_id", "monfreda_crop"),
    [
        ("coffee", "coffee"),
        ("tea", "tea"),
        ("cacao", "cocoa"),
        ("maize", "maize"),
        ("wheat", "wheat"),
        ("olive", "olive"),
        ("wine_grape", "grape"),
    ],
)
def test_profile_names_its_monfreda_crop(crop_id, monfreda_crop):
    profile = load_profile_from_yaml(PROFILES / f"{crop_id}.yaml")
    assert profile["monfreda_crop"] == monfreda_crop
