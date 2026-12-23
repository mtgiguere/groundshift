"""Named regions: the box a run scores, and the countries national context is given for."""

from typing import NamedTuple

from groundshift.models.bounding_box import BoundingBox


class UnknownRegionError(KeyError):
    """The region id is not in the registry."""

    pass


# Named regions covering established crop geographies.
# Bounding boxes are intentionally generous — they capture the full country
# or agricultural zone rather than a tight administrative boundary, so the
# pipeline can detect emerging suitability at the periphery.
_REGISTRY: dict[str, BoundingBox] = {
    "ethiopia": BoundingBox(min_lon=33.0, min_lat=3.0, max_lon=48.0, max_lat=15.0),
    "colombia": BoundingBox(min_lon=-79.0, min_lat=-4.0, max_lon=-67.0, max_lat=13.0),
    "central_america": BoundingBox(min_lon=-92.0, min_lat=7.0, max_lon=-77.0, max_lat=18.0),
}


class Country(NamedTuple):
    """A country a region is for, by code and name."""

    iso3: str  # ISO 3166-1 alpha-3, as survey data such as Prindex keys countries
    name: str


# The countries each region is named for. The boxes reach into neighbours
# (Ethiopia's into Kenya and Sudan, Central America's into southern Mexico);
# national context, such as land tenure, is given for these countries only.
_COUNTRIES: dict[str, list[Country]] = {
    "ethiopia": [Country("ETH", "Ethiopia")],
    "colombia": [Country("COL", "Colombia")],
    "central_america": [
        Country("BLZ", "Belize"),
        Country("GTM", "Guatemala"),
        Country("HND", "Honduras"),
        Country("SLV", "El Salvador"),
        Country("NIC", "Nicaragua"),
        Country("CRI", "Costa Rica"),
        Country("PAN", "Panama"),
    ],
}


def region_ids() -> list[str]:
    """The named regions a run accepts, in registry order."""
    return list(_REGISTRY)


def region_countries(region_id: str) -> list[Country]:
    """Return the countries a named region is for.

    Raises UnknownRegionError if the id is not in the registry.
    """
    if region_id not in _REGISTRY:
        raise UnknownRegionError(region_id)
    return list(_COUNTRIES[region_id])


def resolve_region(region_id: str) -> BoundingBox:
    """Return the BoundingBox for a named region.

    Raises UnknownRegionError if the id is not in the registry.
    """
    if region_id not in _REGISTRY:
        raise UnknownRegionError(region_id)
    return _REGISTRY[region_id]
