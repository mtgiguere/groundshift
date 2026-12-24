"""Crop profiles are UTF-8: citations carry names and units like "Alègre" and "°C"."""

from pathlib import Path

import pytest

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

CITATION = "Optimum 18-21 °C: Alègre (1959) — via DaMatta et al."


def test_profile_text_is_read_as_utf8_whatever_the_platform_default(tmp_path: Path):
    # Windows defaults to cp1252, which turned "°C" into "Â°C" and "—" into "â€”".
    path = tmp_path / "crop.yaml"
    path.write_text(f"crop_id: crop\nthreshold_sources:\n  t: '{CITATION}'\n", encoding="utf-8")
    assert load_profile_from_yaml(path)["threshold_sources"]["t"] == CITATION


def _profile_file(
    tmp_path: Path,
    variable: str,
    bounds: tuple[str, str, str, str],
    provenance: str | None = None,
) -> Path:
    vmin, omin, omax, vmax = bounds
    if provenance is None:
        provenance = f"threshold_sources:\n  {variable}: A cited source (2020)\n"
    path = tmp_path / "crop.yaml"
    path.write_text(
        "crop_id: crop\n"
        "climate_envelope:\n"
        "  thresholds:\n"
        f"    {variable}:\n"
        f"      viable_min: {vmin}\n"
        f"      optimal_min: {omin}\n"
        f"      optimal_max: {omax}\n"
        f"      viable_max: {vmax}\n" + provenance,
        encoding="utf-8",
    )
    return path


def test_variable_names_must_state_their_unit(tmp_path: Path):
    # Engines work on any numbers, but only if the unit is unambiguous:
    # names end in _c (degrees Celsius), _mm, _m or _months.
    import pytest

    path = _profile_file(tmp_path, "mean_annual_temp", ("10", "18", "21", "34"))
    with pytest.raises(ValueError, match="mean_annual_temp.*_c, _mm, _m, _months"):
        load_profile_from_yaml(path)


def test_fahrenheit_temperatures_are_refused(tmp_path: Path):
    # 64-70 °F is coffee's 18-21 °C optimum: plausible-looking, silently wrong.
    import pytest

    path = _profile_file(tmp_path, "mean_annual_temp_c", ("50", "64", "70", "93"))
    with pytest.raises(ValueError, match="Celsius"):
        load_profile_from_yaml(path)


def test_open_bounds_and_real_celsius_values_are_accepted(tmp_path: Path):
    path = _profile_file(tmp_path, "warmest_month_max_temp_c", ("-.inf", "-.inf", "30", "35"))
    assert load_profile_from_yaml(path)["crop_id"] == "crop"


def test_negative_rainfall_is_refused(tmp_path: Path):
    import pytest

    path = _profile_file(tmp_path, "annual_precipitation_mm", ("-100", "600", "1200", "1800"))
    with pytest.raises(ValueError, match="annual_precipitation_mm"):
        load_profile_from_yaml(path)


def test_a_count_of_months_is_a_unit(tmp_path: Path):
    # dry_months: a coffee trapezoid reaches below 0 because the source rates
    # 0 dry months moderately suitable (see coffee.yaml).
    path = _profile_file(tmp_path, "dry_months", ("-2", "1", "4", "7"))
    assert load_profile_from_yaml(path)["crop_id"] == "crop"


def test_an_index_is_a_ratio_from_0_to_1(tmp_path: Path):
    # frost_index: GAEZ v4's permafrost cut-off, 0.570.
    path = _profile_file(tmp_path, "frost_index", ("0", "0", "0.570", "0.570"))
    assert load_profile_from_yaml(path)["crop_id"] == "crop"


def test_an_index_threshold_outside_0_to_1_is_refused(tmp_path: Path):
    # 57 for 0.570 (a percentage): plausible-looking, silently wrong.
    import pytest

    path = _profile_file(tmp_path, "frost_index", ("0", "0", "57", "57"))
    with pytest.raises(ValueError, match="frost_index.*0 to 1"):
        load_profile_from_yaml(path)


# --- Refuse what can't be true: every threshold declares where it came from


def test_a_threshold_without_a_source_or_an_uncited_reason_is_refused(tmp_path: Path):
    # Not knowing a number is allowed; not saying so is not.
    import pytest

    path = _profile_file(tmp_path, "mean_annual_temp_c", ("10", "18", "21", "34"), provenance="")
    with pytest.raises(ValueError, match="mean_annual_temp_c.*threshold_sources.*uncited"):
        load_profile_from_yaml(path)


def test_an_uncited_threshold_with_its_reason_is_accepted(tmp_path: Path):
    path = _profile_file(
        tmp_path,
        "mean_annual_temp_c",
        ("10", "18", "21", "34"),
        provenance="uncited:\n  mean_annual_temp_c: unrevised profile, source unknown\n",
    )
    assert load_profile_from_yaml(path)["uncited"]["mean_annual_temp_c"]


def test_a_threshold_cannot_be_both_cited_and_uncited(tmp_path: Path):
    import pytest

    both = "threshold_sources:\n  dry_months: Sys 1993\nuncited:\n  dry_months: unknown\n"
    path = _profile_file(tmp_path, "dry_months", ("-2", "1", "4", "7"), provenance=both)
    with pytest.raises(ValueError, match="both"):
        load_profile_from_yaml(path)


def test_an_empty_reason_is_refused(tmp_path: Path):
    import pytest

    path = _profile_file(
        tmp_path, "dry_months", ("-2", "1", "4", "7"), provenance="uncited:\n  dry_months: ''\n"
    )
    with pytest.raises(ValueError, match="dry_months"):
        load_profile_from_yaml(path)


def test_a_reason_for_a_limit_not_scored_is_required(tmp_path: Path):
    import pytest

    path = _profile_file(tmp_path, "mean_annual_temp_c", ("10", "18", "21", "34"))
    text = path.read_text(encoding="utf-8") + "not_scored:\n  dry_months: ''\n"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="not_scored.*dry_months"):
        load_profile_from_yaml(path)


@pytest.mark.parametrize(
    "bounds",
    [("18", "10", "21", "34"), ("10", "21", "18", "34"), ("10", "18", "34", "21")],
)
def test_thresholds_out_of_order_are_refused(tmp_path: Path, bounds):
    path = _profile_file(tmp_path, "mean_annual_temp_c", bounds)
    with pytest.raises(ValueError, match="order"):
        load_profile_from_yaml(path)


@pytest.mark.parametrize("bounds", [("-2", "-1", "4", "7"), ("-2", "1", "13", "14")])
def test_an_optimum_count_of_months_outside_a_year_is_refused(tmp_path: Path, bounds):
    # 150% of a pizza: no place has 13 dry months. Viable ends may reach
    # beyond 0-12 (an interpolation device; see coffee.yaml), optimums may not.
    path = _profile_file(tmp_path, "dry_months", bounds)
    with pytest.raises(ValueError, match="0 to 12"):
        load_profile_from_yaml(path)


# --- growing_season (Ecocrop planting window)

_SEASON_YAML = """
crop_id: test
climate_envelope:
  growing_season:
    method: ecocrop
    crop_cycle_days: {min: 90, max: 250}
    mean_temp_c: {viable_min: 5, optimal_min: 15, optimal_max: 23, viable_max: 27}
    season_rain_mm: {viable_min: 300, optimal_min: 750, optimal_max: 900, viable_max: 1600}
  thresholds: {}
"""


def _season_file(tmp_path, extra="threshold_sources:\n  growing_season: Ecocrop\n", season=None):
    text = _SEASON_YAML if season is None else season
    path = tmp_path / "test.yaml"
    path.write_text(text + extra, encoding="utf-8")
    return path


def test_a_cited_growing_season_loads(tmp_path):
    assert load_profile_from_yaml(_season_file(tmp_path))["climate_envelope"]["growing_season"]


def test_a_growing_season_must_say_where_its_numbers_came_from(tmp_path):
    with pytest.raises(ValueError, match="growing_season"):
        load_profile_from_yaml(_season_file(tmp_path, extra=""))


def test_growing_season_limits_out_of_order_are_refused(tmp_path):
    bad = _SEASON_YAML.replace(
        "optimal_min: 15, optimal_max: 23", "optimal_min: 23, optimal_max: 15"
    )
    with pytest.raises(ValueError, match="mean_temp_c.*out of order"):
        load_profile_from_yaml(_season_file(tmp_path, season=bad))


@pytest.mark.parametrize(
    "cycle", ["{min: 250, max: 90}", "{min: 0, max: 90}", "{min: 90, max: 400}"]
)
def test_an_impossible_crop_cycle_is_refused(tmp_path, cycle):
    bad = _SEASON_YAML.replace("{min: 90, max: 250}", cycle)
    with pytest.raises(ValueError, match="crop_cycle_days"):
        load_profile_from_yaml(_season_file(tmp_path, season=bad))


def test_an_unknown_growing_season_method_is_refused(tmp_path):
    bad = _SEASON_YAML.replace("method: ecocrop", "method: guesswork")
    with pytest.raises(ValueError, match="method"):
        load_profile_from_yaml(_season_file(tmp_path, season=bad))


def test_a_growing_season_without_season_rainfall_loads(tmp_path):
    text = "\n".join(line for line in _SEASON_YAML.splitlines() if "season_rain_mm" not in line)
    assert load_profile_from_yaml(_season_file(tmp_path, season=text + "\n"))


# --- winter_season (GAEZ v4 hibernating crops)

_WINTER_YAML = """
crop_id: test
climate_envelope:
  winter_season:
    method: gaez_winter
    dormancy_below_c: 5
    dormancy_max_days: 200
    cold_kill_c: {oceanic: -8, continental: -11}
    vernalization: {tvn: -1, tvopt: 5, tvx: 15, vd0: 10, vd100: 45, after_days: 60}
    cycles:
      - {pre_days: 40, post_days: 120, heat_units: [1400, 1500, 2200, 2500]}
  thresholds: {}
"""


def _winter_file(
    tmp_path, text=_WINTER_YAML, extra="threshold_sources:\n  winter_season: GAEZ v4\n"
):
    path = tmp_path / "test.yaml"
    path.write_text(text + extra, encoding="utf-8")
    return path


def test_a_cited_winter_season_loads(tmp_path):
    assert load_profile_from_yaml(_winter_file(tmp_path))["climate_envelope"]["winter_season"]


def test_a_winter_season_must_say_where_its_numbers_came_from(tmp_path):
    with pytest.raises(ValueError, match="winter_season"):
        load_profile_from_yaml(_winter_file(tmp_path, extra=""))


@pytest.mark.parametrize(
    "good, bad, match",
    [
        ("method: gaez_winter", "method: guesswork", "gaez_winter"),
        ("{tvn: -1, tvopt: 5, tvx: 15", "{tvn: 5, tvopt: -1, tvx: 15", "tvn < tvopt < tvx"),
        ("vd0: 10, vd100: 45", "vd0: 50, vd100: 45", "vd0"),
        ("{oceanic: -8, continental: -11}", "{oceanic: -11, continental: -8}", "continental"),
        ("[1400, 1500, 2200, 2500]", "[1500, 1400, 2200, 2500]", "heat_units"),
        ("{pre_days: 40, post_days: 120", "{pre_days: 300, post_days: 120", "pre_days"),
        ("dormancy_max_days: 200", "dormancy_max_days: 400", "dormancy_max_days"),
    ],
)
def test_an_impossible_winter_season_is_refused(tmp_path, good, bad, match):
    assert good in _WINTER_YAML
    with pytest.raises(ValueError, match=match):
        load_profile_from_yaml(_winter_file(tmp_path, text=_WINTER_YAML.replace(good, bad)))


def test_a_winter_season_names_the_thermal_climates_it_is_kept_out_of(tmp_path):
    def with_not_in(climates):
        block = f"    not_in: {climates}\n  thresholds: {{}}"
        return _WINTER_YAML.replace("  thresholds: {}", block)

    path = _winter_file(tmp_path, text=with_not_in("[boreal, arctic]"))
    assert load_profile_from_yaml(path)["climate_envelope"]["winter_season"]["not_in"] == [
        "boreal", "arctic",
    ]  # fmt: skip
    with pytest.raises(ValueError, match="polar"):
        load_profile_from_yaml(_winter_file(tmp_path, text=with_not_in("[polar]")))


# --- gaez_seasons (GAEZ v4 crop types on their temperature profiles)

_SUBTROPICAL_YAML = """
crop_id: test
climate_envelope:
  gaez_seasons:
    - method: gaez_profile
      name: sub-tropical wheat
      trend: downward
      lgpt5_min_days: 365
      not_in: [tropical lowland]
      cycles:
        - {days: 105, heat_units: [1400, 1500, 2050, 2300]}
      constraints:
        - {days_in: [L6a, L6b], at_most: [0.333, 0.5, 0.5]}
        - {days_in: [L6a, L5a, L4a, L4b, L5b, L6b], at_least: [0.333, 0.167, 0.167]}
        - {days_in: [L1a, L1b], at_most: [0, 0, null]}
  thresholds: {}
"""
_GAEZ_CITED = "threshold_sources:\n  gaez_seasons: GAEZ v4\n"


def _subtropical_file(tmp_path, text=_SUBTROPICAL_YAML, extra=_GAEZ_CITED):
    path = tmp_path / "test.yaml"
    path.write_text(text + extra, encoding="utf-8")
    return path


def test_a_cited_gaez_season_loads(tmp_path):
    envelope = load_profile_from_yaml(_subtropical_file(tmp_path))["climate_envelope"]
    assert envelope["gaez_seasons"][0]["name"] == "sub-tropical wheat"


def test_gaez_seasons_must_say_where_their_numbers_came_from(tmp_path):
    with pytest.raises(ValueError, match="gaez_seasons"):
        load_profile_from_yaml(_subtropical_file(tmp_path, extra=""))


def test_gaez_seasons_are_a_list(tmp_path):
    text = _SUBTROPICAL_YAML.replace("    - method: gaez_profile", "      method: gaez_profile")
    with pytest.raises(ValueError, match="list"):
        load_profile_from_yaml(_subtropical_file(tmp_path, text=text))


def test_two_gaez_seasons_cannot_share_a_name(tmp_path):
    body = _SUBTROPICAL_YAML.split("  gaez_seasons:\n")[1].split("  thresholds:")[0]
    text = _SUBTROPICAL_YAML.replace(body, body + body)
    with pytest.raises(ValueError, match="sub-tropical wheat"):
        load_profile_from_yaml(_subtropical_file(tmp_path, text=text))


def test_the_old_subtropical_season_key_says_where_it_went(tmp_path):
    text = _SUBTROPICAL_YAML.replace(
        "  gaez_seasons:\n    - method", "  subtropical_season:\n      method"
    )
    with pytest.raises(ValueError, match="gaez_seasons"):
        load_profile_from_yaml(_subtropical_file(tmp_path, text=text))


@pytest.mark.parametrize(
    "good, bad, match",
    [
        ("method: gaez_profile", "method: guesswork", "gaez_profile"),
        ("trend: downward", "trend: sideways", "trend"),
        ("lgpt5_min_days: 365", "lgpt5_min_days: 400", "lgpt5_min_days"),
        ("{days: 105,", "{days: 0,", "days"),
        ("[1400, 1500, 2050, 2300]", "[1500, 1400, 2050, 2300]", "heat_units"),
        ("days_in: [L6a, L6b]", "days_in: [L6a, L10b]", "L10b"),
        ("at_most: [0.333, 0.5, 0.5]", "at_most: [0.5, 0.333, 0.5]", "optimum"),
        ("at_least: [0.333, 0.167, 0.167]", "at_least: [0.167, 0.333, 0.333]", "optimum"),
        ("at_most: [0.333, 0.5, 0.5]", "at_most: [0.333, 0.5]", "three"),
        ("at_most: [0.333, 0.5, 0.5]", "at_most: [0.333, 0.5, 0.4]", "not suitable"),
        ("not_in: [tropical lowland]", "not_in: [polar]", "polar"),
    ],
)
def test_an_impossible_gaez_season_is_refused(tmp_path, good, bad, match):
    assert good in _SUBTROPICAL_YAML
    text = _SUBTROPICAL_YAML.replace(good, bad, 1)
    with pytest.raises(ValueError, match=match):
        load_profile_from_yaml(_subtropical_file(tmp_path, text=text))


# Tropical wheat's NDN16 (GAEZ v4 Table A4-3.3): days a year with a minimum below 16 °C.
_NDN16 = "{below_c: 16, at_least: [120, 10, 10]}"


def _with_min_temp_days(value=_NDN16):
    return _SUBTROPICAL_YAML.replace(
        "      not_in:", f"      min_temp_days: {value}\n      not_in:", 1
    )


def test_a_gaez_season_can_count_days_with_a_cool_minimum(tmp_path):
    text = _with_min_temp_days()
    season = load_profile_from_yaml(_subtropical_file(tmp_path, text=text))["climate_envelope"][
        "gaez_seasons"
    ][0]
    assert season["min_temp_days"] == {"below_c": 16, "at_least": [120, 10, 10]}


@pytest.mark.parametrize(
    "value, match",
    [
        ("{at_least: [120, 10, 10]}", "below_c"),
        ("{below_c: cool, at_least: [120, 10, 10]}", "below_c"),
        ("{below_c: 16, at_least: [120, 10]}", "three"),
        ("{below_c: 16, at_least: [10, 120, 10]}", "optimum"),
        ("{below_c: 16, at_least: [120, 10, 20]}", "not suitable"),
        ("{below_c: 16, at_least: [400, 10, 10]}", "365"),
        ("{below_c: 16, at_least: [120, 10, -1]}", "365"),
        ("{below_c: 16, at_most: [120, 10, 10]}", "at_least"),
    ],
)
def test_an_impossible_count_of_cool_days_is_refused(tmp_path, value, match):
    with pytest.raises(ValueError, match=match):
        load_profile_from_yaml(_subtropical_file(tmp_path, text=_with_min_temp_days(value)))


# --- anchors: an irrigated anchor says how we know


def _anchor_file(tmp_path, anchor_lines):
    text = _SEASON_YAML + "threshold_sources:\n  growing_season: Ecocrop\n"
    text += "calibration_anchors:\n  - id: a\n    name: A\n    role: origin_center\n"
    text += "    bbox: [0, 0, 1, 1]\n" + anchor_lines
    path = tmp_path / "test.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_an_irrigated_anchor_with_a_source_loads(tmp_path):
    lines = "    water: irrigated\n    water_source: Zaveri & Lobell 2019\n"
    assert load_profile_from_yaml(_anchor_file(tmp_path, lines))


def test_an_irrigated_anchor_must_say_how_we_know(tmp_path):
    with pytest.raises(ValueError, match="water_source"):
        load_profile_from_yaml(_anchor_file(tmp_path, "    water: irrigated\n"))


def test_an_unknown_anchor_water_regime_is_refused_on_load(tmp_path):
    with pytest.raises(ValueError, match="rainfed, irrigated"):
        load_profile_from_yaml(_anchor_file(tmp_path, "    water: flooded\n"))


def test_an_anchor_with_an_elevation_band_and_its_source_loads(tmp_path):
    lines = "    elevation_m: [991, 2263]\n    elevation_source: Moat et al. 2017\n"
    assert load_profile_from_yaml(_anchor_file(tmp_path, lines))


def test_an_elevation_band_must_say_where_it_comes_from(tmp_path):
    with pytest.raises(ValueError, match="elevation_source"):
        load_profile_from_yaml(_anchor_file(tmp_path, "    elevation_m: [991, 2263]\n"))


@pytest.mark.parametrize("band", ["[991]", "[991, 2263, 3000]", "[low, high]", "1500"])
def test_an_elevation_band_is_two_numbers(tmp_path, band):
    lines = f"    elevation_m: {band}\n    elevation_source: Moat et al. 2017\n"
    with pytest.raises(ValueError, match="elevation_m"):
        load_profile_from_yaml(_anchor_file(tmp_path, lines))


# --- water_balance (GAEZ v4's crop water balance, named by each season)

_WATER_YAML = """
crop_id: test
climate_envelope:
  water_balance:
    method: gaez
    soil_water_mm: 100
    depletion_fraction: 0.55
    crop_types:
      spring wheat:
        stages_pct: [15, 25, 0, 13, 27, 20]
        kc: [0.30, 1.10, 0.30]
        ky: [0.20, 0.20, 0.20, 0.65, 0.55, 0.20]
        ky_total: 1.15
  growing_season:
    method: ecocrop
    crop_cycle_days: {min: 90, max: 250}
    mean_temp_c: {viable_min: 5, optimal_min: 15, optimal_max: 23, viable_max: 27}
    water: spring wheat
  thresholds: {}
"""
_WATER_CITED = "threshold_sources:\n  growing_season: Ecocrop\n  water_balance: GAEZ v4\n"


def _water_file(tmp_path, text=_WATER_YAML, extra=_WATER_CITED):
    path = tmp_path / "test.yaml"
    path.write_text(text + extra, encoding="utf-8")
    return path


def test_a_cited_water_balance_loads(tmp_path):
    envelope = load_profile_from_yaml(_water_file(tmp_path))["climate_envelope"]
    assert envelope["growing_season"]["water"] == "spring wheat"


def test_a_water_balance_must_say_where_its_numbers_came_from(tmp_path):
    extra = "threshold_sources:\n  growing_season: Ecocrop\n"
    with pytest.raises(ValueError, match="water_balance"):
        load_profile_from_yaml(_water_file(tmp_path, extra=extra))


@pytest.mark.parametrize(
    ("good", "bad", "match"),
    [
        ("method: gaez", "method: monthly", "method"),
        ("soil_water_mm: 100", "soil_water_mm: 0", "soil_water_mm"),
        ("depletion_fraction: 0.55", "depletion_fraction: 1.2", "depletion_fraction"),
        ("[15, 25, 0, 13, 27, 20]", "[15, 25, 0, 13, 27, 21]", "add up to 100"),
        ("[15, 25, 0, 13, 27, 20]", "[15, 25, 13, 27, 20]", "six"),
        ("kc: [0.30, 1.10, 0.30]", "kc: [0.30, 1.10]", "kc"),
        ("kc: [0.30, 1.10, 0.30]", "kc: [0.30, -1.10, 0.30]", "kc"),
        ("ky: [0.20, 0.20, 0.20, 0.65, 0.55, 0.20]", "ky: [0.20, 0.20, 0.65, 0.55, 0.20]", "ky"),
        (
            "ky: [0.20, 0.20, 0.20, 0.65, 0.55, 0.20]",
            "ky: [0.20, 0.20, 0.20, -0.65, 0.55, 0.20]",
            "ky",
        ),
        ("ky_total: 1.15", "ky_total: -1", "ky_total"),
        ("water: spring wheat", "water: durum wheat", "durum wheat"),
        ("    water: spring wheat\n", "", "growing_season names no water type"),
    ],
)
def test_an_impossible_water_balance_is_refused(tmp_path, good, bad, match):
    assert _WATER_YAML.count(good) == 1
    with pytest.raises(ValueError, match=match):
        load_profile_from_yaml(_water_file(tmp_path, _WATER_YAML.replace(good, bad)))


def test_a_season_cannot_name_a_water_type_without_a_water_balance(tmp_path):
    start = _WATER_YAML.index("  water_balance:")
    end = _WATER_YAML.index("  growing_season:")
    text = _WATER_YAML[:start] + _WATER_YAML[end:]
    with pytest.raises(ValueError, match="no water_balance"):
        load_profile_from_yaml(
            _water_file(tmp_path, text, "threshold_sources:\n  growing_season: Ecocrop\n")
        )


def test_a_water_balance_needs_a_season_to_judge(tmp_path):
    start = _WATER_YAML.index("  growing_season:")
    end = _WATER_YAML.index("  thresholds:")
    text = _WATER_YAML[:start] + _WATER_YAML[end:]
    with pytest.raises(ValueError, match="season"):
        load_profile_from_yaml(
            _water_file(tmp_path, text, "threshold_sources:\n  water_balance: GAEZ v4\n")
        )


# --- agro_climatic_constraints (GAEZ v4's fc3, named by each season)

_AGC_BLOCK = "  agro_climatic_constraints:\n    method: gaez\n    input_level: low\n"
_AGC_YAML = _WATER_YAML.replace(
    "    water: spring wheat\n", "    water: spring wheat\n    agro_climatic: Spring wheat\n"
).replace("  thresholds: {}\n", _AGC_BLOCK + "  thresholds: {}\n")
_AGC_CITED = _WATER_CITED + "  agro_climatic_constraints: GAEZ v4 Appendix 5-1\n"


def test_cited_agro_climatic_constraints_load(tmp_path):
    profile = load_profile_from_yaml(_water_file(tmp_path, _AGC_YAML, _AGC_CITED))
    envelope = profile["climate_envelope"]
    assert envelope["agro_climatic_constraints"]["input_level"] == "low"
    assert envelope["growing_season"]["agro_climatic"] == "Spring wheat"


def test_agro_climatic_constraints_must_say_where_they_came_from(tmp_path):
    with pytest.raises(ValueError, match="agro_climatic_constraints"):
        load_profile_from_yaml(_water_file(tmp_path, _AGC_YAML, _WATER_CITED))


@pytest.mark.parametrize(
    ("good", "bad", "match"),
    [
        ("    method: gaez\n    input_level", "    method: pyaez\n    input_level", "method"),
        ("input_level: low", "input_level: medium", "input_level"),
        ("    agro_climatic: Spring wheat\n", "", "growing_season names no GAEZ crop type"),
    ],
)
def test_impossible_agro_climatic_constraints_are_refused(tmp_path, good, bad, match):
    assert _AGC_YAML.count(good) == 1
    with pytest.raises(ValueError, match=match):
        load_profile_from_yaml(_water_file(tmp_path, _AGC_YAML.replace(good, bad), _AGC_CITED))


def test_a_season_cannot_name_a_gaez_crop_type_without_the_constraints(tmp_path):
    text = _AGC_YAML.replace(_AGC_BLOCK, "")
    with pytest.raises(ValueError, match="no agro_climatic_constraints"):
        load_profile_from_yaml(_water_file(tmp_path, text, _WATER_CITED))


def test_the_constraints_need_the_water_balance_for_their_growing_period(tmp_path):
    start = _AGC_YAML.index("  water_balance:")
    end = _AGC_YAML.index("  growing_season:")
    text = (_AGC_YAML[:start] + _AGC_YAML[end:]).replace("    water: spring wheat\n", "")
    cited = "threshold_sources:\n  growing_season: Ecocrop\n  agro_climatic_constraints: GAEZ\n"
    with pytest.raises(ValueError, match="water_balance"):
        load_profile_from_yaml(_water_file(tmp_path, text, cited))


# --- GAEZ perennials (core/envelope/perennial.py), scored over the year

_PERENNIAL_YAML = """
crop_id: test
climate_envelope:
  water_balance:
    method: gaez
    soil_water_mm: 100
    depletion_fraction: 0.5
  gaez_seasons:
    - method: gaez_perennial
      name: cocoa (comun)
      cycle_days: 300
      heat_units: [7750, 8500, 9750, 10950]
      not_in: [tropical highland]
      constraints:
        - {days_in: [L4a, L4b], at_most: [0, 0.167, 0.167]}
      humidity:
        - {variable: relative_humidity_fraction, at_least: [0.7, 0.6, 0.6]}
        - {variable: relative_humidity_lowest_month_fraction, at_most: [0.8, 0.85, 0.85]}
      water: {harvest_index: [90, 180]}
      frost_cycle_days: 365
  thresholds: {}
"""
_PERENNIAL_CITED = "threshold_sources:\n  gaez_seasons: GAEZ v4\n  water_balance: GAEZ v4\n"


def _perennial_file(tmp_path, text=_PERENNIAL_YAML, extra=_PERENNIAL_CITED):
    path = tmp_path / "test.yaml"
    path.write_text(text + extra, encoding="utf-8")
    return path


def test_a_cited_perennial_loads_with_a_balance_that_needs_no_crop_types(tmp_path):
    envelope = load_profile_from_yaml(_perennial_file(tmp_path))["climate_envelope"]
    season = envelope["gaez_seasons"][0]
    assert season["water"] == {"harvest_index": [90, 180]}
    assert "crop_types" not in envelope["water_balance"]


@pytest.mark.parametrize(
    "good, bad, match",
    [
        ("method: gaez_perennial", "method: perennial", "gaez_perennial"),
        ("cycle_days: 300", "cycle_days: 0", "cycle_days"),
        ("      cycle_days: 300\n", "", "cycle_days"),
        ("[7750, 8500, 9750, 10950]", "[8500, 7750, 9750, 10950]", "heat_units"),
        ("days_in: [L4a, L4b]", "days_in: [N4]", "N4"),
        ("at_most: [0, 0.167, 0.167]", "at_most: [0, 0.167, 1.5]", "0 to 1"),
        ("at_most: [0, 0.167, 0.167]", "at_most: [0.167, 0, 0]", "optimum"),
        # A null optimum raised TypeError from float(None); only not suitable may be null.
        ("at_most: [0, 0.167, 0.167]", "at_most: [null, 0.167, 0.167]", "must be numbers"),
        ("at_most: [0, 0.167, 0.167]", "at_most: [0, true, 0.167]", "must be numbers"),
        ("variable: relative_humidity_fraction", "variable: dew_point_c", "dew_point_c"),
        ("at_least: [0.7, 0.6, 0.6]", "at_least: [0.6, 0.7, 0.7]", "optimum"),
        ("at_least: [0.7, 0.6, 0.6]", "at_least: [70, 60, 60]", "0 to 1"),
        # A null optimum was called a percentage.
        ("at_least: [0.7, 0.6, 0.6]", "at_least: [null, 0.6, 0.6]", "must be numbers"),
        ("at_least: [0.7, 0.6, 0.6]", "at_least: [0.7, 0.6, null]", "not suitable"),
        ("at_least: [0.7, 0.6, 0.6]", "at_least: [0.7, 0.6, 0.65]", "not suitable"),
        ("at_most: [0.8, 0.85, 0.85]", "at_most: [0.8, 0.85]", "three"),
        ("harvest_index: [90, 180]", "harvest_index: [90, 0]", "harvest_index"),
        ("harvest_index: [90, 180]", "harvest_index: [90]", "harvest_index"),
        ("frost_cycle_days: 365", "frost_cycle_days: 400", "frost_cycle_days"),
        ("not_in: [tropical highland]", "not_in: [highlands]", "highlands"),
    ],
)
def test_an_impossible_perennial_is_refused(tmp_path, good, bad, match):
    assert _PERENNIAL_YAML.count(good) == 1
    with pytest.raises(ValueError, match=match):
        load_profile_from_yaml(_perennial_file(tmp_path, _PERENNIAL_YAML.replace(good, bad)))


def test_a_perennials_water_needs_the_balance_for_its_soil(tmp_path):
    start = _PERENNIAL_YAML.index("  water_balance:")
    end = _PERENNIAL_YAML.index("  gaez_seasons:")
    text = _PERENNIAL_YAML[:start] + _PERENNIAL_YAML[end:]
    with pytest.raises(ValueError, match="no water_balance"):
        load_profile_from_yaml(
            _perennial_file(tmp_path, text, "threshold_sources:\n  gaez_seasons: G\n")
        )


def test_a_balance_for_annual_seasons_still_needs_their_crop_types(tmp_path):
    text = (
        _WATER_YAML.split("    crop_types:")[0]
        + "  growing_season:"
        + _WATER_YAML.split("  growing_season:")[1]
    )
    with pytest.raises(ValueError, match="crop type"):
        load_profile_from_yaml(_water_file(tmp_path, text))


def test_a_humidity_threshold_is_a_fraction(tmp_path):
    path = _profile_file(tmp_path, "relative_humidity_fraction", ("0.5", "0.7", "0.85", "0.9"))
    assert load_profile_from_yaml(path)["climate_envelope"]["thresholds"]
    path = _profile_file(tmp_path, "relative_humidity_fraction", ("50", "70", "85", "90"))
    with pytest.raises(ValueError, match="0 to 1"):
        load_profile_from_yaml(path)


@pytest.mark.parametrize(
    "bounds",
    [("-.inf", "1200", "1800", "4200"), ("750", "1200", "1800", ".inf")],
    ids=["lower", "upper"],
)
def test_a_side_half_open_is_refused_by_name(tmp_path, bounds):
    # A viable limit at infinity with a finite optimum on its side scored inf/inf,
    # NaN, between them. A side is left open with both its limits infinite.
    with pytest.raises(ValueError, match="annual_precipitation_mm.*both"):
        load_profile_from_yaml(_profile_file(tmp_path, "annual_precipitation_mm", bounds))
