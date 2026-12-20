import pytest

from groundshift.models.bounding_box import BoundingBox
from groundshift.regions.resolver import UnknownRegionError, resolve_region


def test_resolve_ethiopia_returns_bounding_box():
    result = resolve_region("ethiopia")
    assert isinstance(result, BoundingBox)


def test_resolve_unknown_region_raises_unknown_region_error():
    with pytest.raises(UnknownRegionError, match="unknown_place"):
        resolve_region("unknown_place")


def test_resolve_colombia_returns_bounding_box():
    result = resolve_region("colombia")
    assert isinstance(result, BoundingBox)


def test_resolve_central_america_returns_bounding_box():
    result = resolve_region("central_america")
    assert isinstance(result, BoundingBox)


class TestRegionCountries:
    """The countries a region is named for: prescribe gives their land tenure context."""

    def test_ethiopia_and_colombia_are_their_own_countries(self):
        from groundshift.regions.resolver import Country, region_countries

        assert region_countries("ethiopia") == [Country("ETH", "Ethiopia")]
        assert region_countries("colombia") == [Country("COL", "Colombia")]

    def test_central_america_is_its_seven_countries(self):
        from groundshift.regions.resolver import region_countries

        assert [c.iso3 for c in region_countries("central_america")] == [
            "BLZ",
            "GTM",
            "HND",
            "SLV",
            "NIC",
            "CRI",
            "PAN",
        ]

    def test_every_region_names_its_countries(self):
        from groundshift.regions.resolver import _REGISTRY, region_countries

        for region_id in _REGISTRY:
            assert region_countries(region_id)

    def test_an_unknown_region_is_refused(self):
        import pytest

        from groundshift.regions.resolver import UnknownRegionError, region_countries

        with pytest.raises(UnknownRegionError):
            region_countries("atlantis")


class TestRegionIds:
    def test_every_region_that_resolves_is_listed(self):
        from groundshift.regions.resolver import region_countries, region_ids

        ids = region_ids()
        assert ids == ["ethiopia", "colombia", "central_america"]
        for region_id in ids:
            resolve_region(region_id)
            region_countries(region_id)
