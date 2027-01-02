"""Field observations: what people on the ground saw, in a fixed format that
refuses farm-level places, people's names, and records with no source or years."""

from datetime import date, timedelta

import pytest
import yaml

from groundshift.core.observations.field_observations import (
    CAUSES,
    CLIMATE_CAUSES,
    HOW_KNOWN,
    MIN_BOX_DEGREES,
    SEEN,
    ObservationError,
    load_observations,
    shareable,
)
from groundshift.models.bounding_box import BoundingBox


def _observation(**changes):
    entry = {
        "id": "gedeo-decline",
        "crop": "coffee",
        "area": {"bbox": [38.1, 5.9, 38.4, 6.2]},
        "place": "Gedeo zone",
        "years": [2015, 2023],
        "seen": "crop_declining",
        "cause": ["drought", "heat"],
        "how_known": "farmer_survey",
        "extent": "41 of 60 farms surveyed",
        "recorded": date(2026, 11, 30),
        "source": "Union extension report, November 2026",
    }
    entry.update(changes)
    return {k: v for k, v in entry.items() if v is not None}


def _write(folder, observations=None, name="a-union", region="ethiopia", local=False, **top):
    content = {"contributor": "A Coffee Union", "licence": "CC-BY-4.0"}
    content.update(top)
    content["observations"] = [_observation()] if observations is None else observations
    content = {k: v for k, v in content.items() if v is not None}
    where = folder / "local" / region if local else folder / region
    where.mkdir(parents=True, exist_ok=True)
    path = where / f"{name}.yaml"
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")
    return path


class TestWhatLoads:
    def test_a_record_is_read_with_its_file_contributor_and_region(self, tmp_path):
        path = _write(tmp_path)
        (obs,) = load_observations(tmp_path)
        assert (obs.id, obs.region, obs.contributor, obs.licence) == (
            "gedeo-decline",
            "ethiopia",
            "A Coffee Union",
            "CC-BY-4.0",
        )
        assert obs.file == path and obs.local is False
        assert obs.area == BoundingBox(38.1, 5.9, 38.4, 6.2)
        assert obs.years == (2015, 2023)
        assert obs.cause == ("drought", "heat")
        assert obs.recorded == date(2026, 11, 30)
        assert (obs.crop, obs.to, obs.place) == ("coffee", None, "Gedeo zone")

    def test_a_cause_left_out_is_unknown(self, tmp_path):
        _write(tmp_path, [_observation(cause=None)])
        assert load_observations(tmp_path)[0].cause == ("unknown",)

    def test_a_vegetation_record_needs_no_crop(self, tmp_path):
        _write(tmp_path, [_observation(crop=None, seen="greening", cause=["conservation"])])
        assert load_observations(tmp_path)[0].crop is None

    def test_a_switch_says_to_what(self, tmp_path):
        _write(tmp_path, [_observation(seen="crop_switched", to="khat")])
        assert load_observations(tmp_path)[0].to == "khat"

    def test_crops_are_read_in_lower_case(self, tmp_path):
        _write(tmp_path, [_observation(crop="Coffee", seen="crop_switched", to="Khat")])
        (obs,) = load_observations(tmp_path)
        assert (obs.crop, obs.to) == ("coffee", "khat")

    def test_the_template_beside_the_regions_is_not_read(self, tmp_path):
        _write(tmp_path)
        (tmp_path / "TEMPLATE.yaml").write_text("contributor: Your organisation\n")
        assert len(load_observations(tmp_path)) == 1

    def test_no_folder_is_no_observations(self, tmp_path):
        assert load_observations(tmp_path / "none") == []

    def test_a_local_file_is_read_and_marked_local(self, tmp_path):
        _write(tmp_path, local=True, licence="all rights reserved")
        (obs,) = load_observations(tmp_path)
        assert obs.local is True and obs.licence == "all rights reserved"


class TestWhatIsRefused:
    def _refused(self, tmp_path, match, observations=None, **top):
        _write(tmp_path, observations, **top)
        with pytest.raises(ObservationError, match=match):
            load_observations(tmp_path)

    def test_a_box_smaller_than_the_least_side(self, tmp_path):
        # 0.05 degrees across is about 5 km: a farm could be found from it.
        small = _observation(area={"bbox": [38.1, 5.9, 38.15, 6.2]})
        self._refused(tmp_path, r"at least 0\.1° a side", [small])

    def test_a_point_or_any_other_kind_of_place(self, tmp_path):
        point = _observation(area={"point": [38.1, 5.9]})
        self._refused(tmp_path, "point", [point])

    def test_an_admin_unit_until_one_can_be_read(self, tmp_path):
        admin = _observation(area={"admin": "ETH-ADM3-1"})
        self._refused(tmp_path, "admin units are not read yet", [admin])

    def test_a_box_outside_its_regions(self, tmp_path):
        kenya = _observation(area={"bbox": [36.7, -1.4, 36.9, -1.2]})
        self._refused(tmp_path, "outside ethiopia", [kenya])

    def test_a_folder_that_names_no_region(self, tmp_path):
        self._refused(tmp_path, "atlantis", region="atlantis")

    def test_a_field_the_format_does_not_have(self, tmp_path):
        # A name, a phone number, a farm's coordinates: no field holds them.
        named = _observation(farmer="Abebe")
        self._refused(tmp_path, "farmer", [named])

    def test_a_file_field_the_format_does_not_have(self, tmp_path):
        self._refused(tmp_path, "phone", phone="+251")

    def test_a_record_without_a_source(self, tmp_path):
        self._refused(tmp_path, "source", [_observation(source=None)])
        self._refused(tmp_path, "source", [_observation(source="  ")])

    def test_a_record_without_years(self, tmp_path):
        self._refused(tmp_path, "years", [_observation(years=None)])

    def test_years_out_of_order_or_after_the_record(self, tmp_path):
        self._refused(tmp_path, "years", [_observation(years=[2023, 2015])])
        self._refused(tmp_path, "after it was recorded", [_observation(years=[2015, 2027])])

    def test_a_record_dated_in_the_future(self, tmp_path):
        later = date.today() + timedelta(days=2)
        self._refused(tmp_path, "future", [_observation(recorded=later, years=[2015, 2020])])

    def test_something_seen_that_is_not_on_the_list(self, tmp_path):
        self._refused(tmp_path, "crop_declining", [_observation(seen="worse")])

    def test_a_switch_without_its_crop_or_a_crop_without_a_switch(self, tmp_path):
        self._refused(tmp_path, "to:", [_observation(seen="crop_switched")])
        self._refused(tmp_path, "to:", [_observation(to="khat")])

    def test_a_crop_record_without_its_crop(self, tmp_path):
        self._refused(tmp_path, "names its crop", [_observation(crop=None)])

    def test_a_cause_or_way_of_knowing_not_on_the_list(self, tmp_path):
        self._refused(tmp_path, "cause", [_observation(cause=["bad luck"])])
        self._refused(tmp_path, "how_known", [_observation(how_known="rumour")])

    def test_the_same_id_twice_in_a_file(self, tmp_path):
        self._refused(tmp_path, "used twice", [_observation(), _observation()])

    def test_a_file_without_its_contributor_or_licence(self, tmp_path):
        self._refused(tmp_path, "contributor", contributor=None)
        self._refused(tmp_path, "licence: the terms", licence="")

    def test_a_local_file_without_a_licence(self, tmp_path):
        _write(tmp_path, local=True, licence="")
        with pytest.raises(ObservationError, match="licence: the terms"):
            load_observations(tmp_path)

    def test_a_file_that_is_not_a_set_of_fields(self, tmp_path):
        path = _write(tmp_path)
        path.write_text("- just\n- a list\n", encoding="utf-8")
        with pytest.raises(ObservationError, match="a file holds contributor"):
            load_observations(tmp_path)

    def test_a_record_that_is_not_a_set_of_fields(self, tmp_path):
        self._refused(tmp_path, "a record is a set of fields", ["coffee failed"])

    def test_a_record_with_a_blank_id(self, tmp_path):
        self._refused(tmp_path, "id: a name for the record", [_observation(id="  ")])

    def test_an_empty_list_of_causes(self, tmp_path):
        self._refused(tmp_path, "cause: a list from", [_observation(cause=[])])

    @pytest.mark.parametrize(
        "area",
        [
            "Gedeo zone",
            {"bbox": [38.1, 5.9, 38.4]},
            {"bbox": [38.1, 5.9, 38.4, "6.2"]},
            {"bbox": [38.4, 5.9, 38.1, 6.2]},  # east of its own east side
        ],
    )
    def test_an_area_that_is_not_a_box(self, tmp_path, area):
        self._refused(tmp_path, "area: ", [_observation(area=area)])

    @pytest.mark.parametrize("recorded", ["last spring", 2026])
    def test_a_record_whose_date_is_not_one(self, tmp_path, recorded):
        self._refused(tmp_path, "is not a date such as", [_observation(recorded=recorded)])

    def test_a_file_outside_a_regions_folder(self, tmp_path):
        # Silently skipped, a contributor would think their records were read.
        local = tmp_path / "local"
        for misplaced in (tmp_path / "a.yaml", local / "a.yaml", local / "TEMPLATE.yaml"):
            misplaced.parent.mkdir(parents=True, exist_ok=True)
            misplaced.write_text("contributor: A Coffee Union\n")
            with pytest.raises(ObservationError, match="a region's folder"):
                load_observations(tmp_path)
            misplaced.unlink()

    def test_a_file_with_no_observations(self, tmp_path):
        self._refused(tmp_path, "observations", [])

    def test_a_licence_that_forbids_sharing_outside_local(self, tmp_path):
        self._refused(tmp_path, "field_observations/local", licence="CC-BY-NC-4.0")

    def test_the_message_names_the_file_and_the_record(self, tmp_path):
        path = _write(tmp_path, [_observation(seen="worse")])
        with pytest.raises(ObservationError) as refused:
            load_observations(tmp_path)
        assert str(path) in str(refused.value) and "gedeo-decline" in str(refused.value)


class TestTheLists:
    def test_what_can_be_seen(self):
        assert SEEN == (
            "crop_declining",
            "crop_abandoned",
            "crop_expanding",
            "crop_switched",
            "crop_unchanged",
            "greening",
            "browning",
            "vegetation_unchanged",
        )

    def test_the_climate_causes_are_among_the_causes(self):
        assert CLIMATE_CAUSES == ("drought", "heat", "erratic_rain", "frost")
        assert set(CLIMATE_CAUSES) < set(CAUSES) and "unknown" in CAUSES

    def test_how_it_is_known(self):
        assert HOW_KNOWN == ("field_visit", "farmer_survey", "extension_records", "published_study")

    def test_the_least_box(self):
        assert MIN_BOX_DEGREES == 0.1

    def test_licences_that_let_a_file_be_shared(self):
        assert shareable("CC-BY-4.0") and shareable("CC0-1.0") and shareable("ODbL-1.0")
        assert not shareable("CC-BY-NC-4.0") and not shareable("all rights reserved")
