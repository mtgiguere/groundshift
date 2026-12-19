"""Every shipped profile says where each threshold came from, or that nobody knows.

Unrevised profiles were written without a recorded source; they run, but
every output says so. Limits a crop is known to have but that are not scored
are listed with the reason, so a missing number is never mistaken for a
checked one.
"""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

_PROFILES_DIR = Path(__file__).parents[3] / "crop_profiles"
_UNREVISED = ["cacao", "olive", "wheat", "wine_grape"]


@pytest.mark.parametrize("path", sorted(_PROFILES_DIR.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_shipped_profile_loads(path):
    assert load_profile_from_yaml(path)["crop_id"] == path.stem


@pytest.mark.parametrize("crop", _UNREVISED)
def test_unrevised_profiles_declare_every_threshold_uncited(crop):
    profile = load_profile_from_yaml(_PROFILES_DIR / f"{crop}.yaml")
    thresholds = profile["climate_envelope"]["thresholds"]
    assert set(profile["uncited"]) == set(thresholds)
    assert not profile.get("threshold_sources")


def test_cacao_says_its_dry_season_is_not_scored_and_why():
    profile = load_profile_from_yaml(_PROFILES_DIR / "cacao.yaml")
    reason = profile["not_scored"]["dry season"]
    for text in ("Schroth", "100 mm", "3.7"):
        assert text in reason
