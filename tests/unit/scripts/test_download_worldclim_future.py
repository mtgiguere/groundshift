"""
Unit tests for the WorldClim CMIP6 future ingest script's pure functions.

The download itself (I/O boundary) is not tested here.
"""

from scripts.ingest.download_worldclim_future import _download_url, _missing_files


class TestDownloadUrl:
    def test_points_at_worldclims_cmip6_10m_folder_for_the_model_and_scenario(self):
        name = "wc2.1_10m_tmin_MRI-ESM2-0_ssp585_2081-2100.tif"
        assert _download_url("MRI-ESM2-0", "ssp585", name) == (
            "https://geodata.ucdavis.edu/cmip6/10m/MRI-ESM2-0/ssp585/" + name
        )


class TestMissingFiles:
    def test_no_models_means_nothing_to_download(self, tmp_path):
        assert _missing_files(tmp_path, gcms=[], scenarios=["ssp245"], horizons=[2040]) == []

    def test_every_model_scenario_and_period_needs_monthly_tmin_tmax_and_prec(self, tmp_path):
        missing = _missing_files(
            tmp_path, gcms=["A", "B"], scenarios=["ssp245", "ssp585"], horizons=[2040]
        )
        assert missing == [
            (gcm, ssp, f"wc2.1_10m_{v}_{gcm}_{ssp}_2021-2040.tif")
            for gcm in ("A", "B")
            for ssp in ("ssp245", "ssp585")
            for v in ("tmin", "tmax", "prec")
        ]

    def test_files_already_present_are_skipped(self, tmp_path):
        for v in ("tmin", "tmax", "prec"):
            (tmp_path / f"wc2.1_10m_{v}_A_ssp245_2081-2100.tif").touch()
        (tmp_path / "wc2.1_10m_tmin_A_ssp245_2041-2060.tif").touch()
        missing = _missing_files(tmp_path, gcms=["A"], scenarios=["ssp245"], horizons=[2060, 2100])
        assert missing == [
            ("A", "ssp245", "wc2.1_10m_tmax_A_ssp245_2041-2060.tif"),
            ("A", "ssp245", "wc2.1_10m_prec_A_ssp245_2041-2060.tif"),
        ]
