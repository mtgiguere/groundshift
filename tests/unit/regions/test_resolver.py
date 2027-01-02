import pytest

from groundshift.regions.resolver import UnknownRegionError, resolve_region


@pytest.mark.parametrize(
    ("region", "place", "lon", "lat"),
    [
        ("ethiopia", "Addis Ababa", 38.7, 9.0),
        ("ethiopia", "Mekelle, in the north", 39.5, 13.5),
        ("ethiopia", "Moyale, in the south", 39.1, 3.5),
        ("colombia", "Bogotá", -74.1, 4.7),
        ("colombia", "Leticia, in the south", -69.9, -4.0),
        ("colombia", "Riohacha, in the north", -72.9, 11.5),
        ("central_america", "Guatemala City", -90.5, 14.6),
        ("central_america", "Panama City", -79.5, 9.0),
    ],
)
def test_a_regions_box_holds_its_places(region, place, lon, lat):
    box = resolve_region(region)
    assert box.min_lon <= lon <= box.max_lon and box.min_lat <= lat <= box.max_lat


def test_resolve_unknown_region_raises_unknown_region_error():
    with pytest.raises(UnknownRegionError, match="unknown_place"):
        resolve_region("unknown_place")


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
