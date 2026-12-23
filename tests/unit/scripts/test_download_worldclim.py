from pathlib import Path

from scripts.ingest.download_worldclim import (
    _all_files_present,
    _bio_url,
    _elev_url,
    _expected_filenames,
    _monthly_filenames,
    _monthly_url,
)


def test_bio_url_points_to_ucdavis_for_10m_resolution():
    url = _bio_url("10m")
    assert "geodata.ucdavis.edu" in url
    assert "10m" in url
    assert url.endswith(".zip")


def test_elev_url_points_to_ucdavis_for_10m_resolution():
    url = _elev_url("10m")
    assert "geodata.ucdavis.edu" in url
    assert "10m" in url
    assert url.endswith(".zip")


def test_expected_filenames_are_exactly_what_worldclim_source_needs():
    # WorldClimSource maps: mean_annual_temp_c → bio_1,
    #                       warmest_month_max_temp_c → bio_5,
    #                       coldest_month_min_temp_c → bio_6,
    #                       warmest_quarter_temp_c → bio_10,
    #                       annual_precipitation_mm → bio_12,
    #                       altitude_m → elev
    # The download must produce exactly these files — no more, no less.
    assert set(_expected_filenames("10m")) == {
        "wc2.1_10m_bio_1.tif",
        "wc2.1_10m_bio_5.tif",
        "wc2.1_10m_bio_6.tif",
        "wc2.1_10m_bio_10.tif",
        "wc2.1_10m_bio_12.tif",
        "wc2.1_10m_elev.tif",
    }


def test_monthly_url_points_to_the_variables_zip():
    assert _monthly_url("tmin", "10m") == (
        "https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_10m_tmin.zip"
    )


def test_monthly_filenames_are_twelve_months_of_every_variable_a_run_reads():
    # What WorldClimNormalsProvider reads; the vapour pressure that
    # WorldClimHumiditySource reads for relative humidity; and the solar
    # radiation and wind Penman-Monteith ET0 reads (core/envelope/et0.py).
    names = _monthly_filenames("10m")
    assert len(names) == 72
    assert "wc2.1_10m_tmin_01.tif" in names
    assert "wc2.1_10m_tmax_07.tif" in names
    assert "wc2.1_10m_prec_12.tif" in names
    assert "wc2.1_10m_vapr_03.tif" in names
    assert "wc2.1_10m_srad_05.tif" in names
    assert "wc2.1_10m_wind_11.tif" in names


def test_a_setup_missing_only_radiation_and_wind_downloads_only_them(tmp_path: Path, monkeypatch):
    # A setup made before Penman-Monteith became the default.
    from scripts.ingest import download_worldclim as dw

    for name in _expected_filenames("10m") + _monthly_filenames("10m"):
        if "_srad_" not in name and "_wind_" not in name:
            (tmp_path / name).touch()
    fetched = []
    monkeypatch.setattr(
        dw, "_download_and_extract", lambda url, members, dest_dir: fetched.append(url)
    )
    dw.download_worldclim(tmp_path)
    assert fetched == [_monthly_url("srad", "10m"), _monthly_url("wind", "10m")]


def test_a_setup_missing_only_vapour_pressure_downloads_only_it(tmp_path: Path, monkeypatch):
    from scripts.ingest import download_worldclim as dw

    for name in _expected_filenames("10m") + _monthly_filenames("10m"):
        if "_vapr_" not in name:
            (tmp_path / name).touch()
    fetched = []
    monkeypatch.setattr(
        dw, "_download_and_extract", lambda url, members, dest_dir: fetched.append(url)
    )
    dw.download_worldclim(tmp_path)
    assert fetched == [_monthly_url("vapr", "10m")]


def test_all_files_present_is_false_when_a_monthly_file_is_missing(tmp_path: Path):
    for name in _expected_filenames("10m") + _monthly_filenames("10m"):
        (tmp_path / name).touch()
    (tmp_path / "wc2.1_10m_prec_06.tif").unlink()
    assert not _all_files_present(tmp_path, "10m")


def test_all_files_present_returns_true_when_all_exist(tmp_path: Path):
    for name in _expected_filenames("10m") + _monthly_filenames("10m"):
        (tmp_path / name).touch()
    assert _all_files_present(tmp_path, "10m")


def test_all_files_present_returns_false_when_one_missing(tmp_path: Path):
    (tmp_path / "wc2.1_10m_bio_1.tif").touch()
    (tmp_path / "wc2.1_10m_bio_12.tif").touch()
    # elev is absent
    assert not _all_files_present(tmp_path, "10m")
