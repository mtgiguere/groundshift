"""
Unit tests for the WorldClim CMIP6 future ingest script's pure functions.

The download itself (I/O boundary) is not tested here.
"""

from scripts.ingest.download_worldclim_future import _download_url, _missing_files


class TestDownloadUrl:
    def test_points_at_worldclims_cmip6_10m_folder_for_the_model_and_scenario(self):
        name = "wc2.1_10m_bioc_MRI-ESM2-0_ssp585_2081-2100.tif"
        assert _download_url("MRI-ESM2-0", "ssp585", name) == (
            "https://geodata.ucdavis.edu/cmip6/10m/MRI-ESM2-0/ssp585/" + name
        )


class TestMissingFiles:
    def test_no_models_means_nothing_to_download(self, tmp_path):
        assert _missing_files(tmp_path, gcms=[], scenarios=["ssp245"], horizons=[2040]) == []

    def test_every_model_scenario_and_period_combination_is_listed(self, tmp_path):
        missing = _missing_files(
            tmp_path, gcms=["A", "B"], scenarios=["ssp245", "ssp585"], horizons=[2040]
        )
        assert missing == [
            ("A", "ssp245", "wc2.1_10m_bioc_A_ssp245_2021-2040.tif"),
            ("A", "ssp585", "wc2.1_10m_bioc_A_ssp585_2021-2040.tif"),
            ("B", "ssp245", "wc2.1_10m_bioc_B_ssp245_2021-2040.tif"),
            ("B", "ssp585", "wc2.1_10m_bioc_B_ssp585_2021-2040.tif"),
        ]

    def test_files_already_present_are_skipped(self, tmp_path):
        (tmp_path / "wc2.1_10m_bioc_A_ssp245_2081-2100.tif").touch()
        missing = _missing_files(tmp_path, gcms=["A"], scenarios=["ssp245"], horizons=[2060, 2100])
        assert missing == [("A", "ssp245", "wc2.1_10m_bioc_A_ssp245_2041-2060.tif")]
