"""Crop profiles are UTF-8: citations carry names and units like "Alègre" and "°C"."""

from pathlib import Path

from groundshift.core.envelope.yaml_loader import load_profile_from_yaml

CITATION = "Optimum 18-21 °C: Alègre (1959) — via DaMatta et al."


def test_profile_text_is_read_as_utf8_whatever_the_platform_default(tmp_path: Path):
    # Windows defaults to cp1252, which turned "°C" into "Â°C" and "—" into "â€”".
    path = tmp_path / "crop.yaml"
    path.write_text(f"crop_id: crop\nthreshold_sources:\n  t: '{CITATION}'\n", encoding="utf-8")
    assert load_profile_from_yaml(path)["threshold_sources"]["t"] == CITATION


def _profile_file(tmp_path: Path, variable: str, bounds: tuple[str, str, str, str]) -> Path:
    vmin, omin, omax, vmax = bounds
    path = tmp_path / "crop.yaml"
    path.write_text(
        "crop_id: crop\n"
        "climate_envelope:\n"
        "  thresholds:\n"
        f"    {variable}:\n"
        f"      viable_min: {vmin}\n"
        f"      optimal_min: {omin}\n"
        f"      optimal_max: {omax}\n"
        f"      viable_max: {vmax}\n",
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
